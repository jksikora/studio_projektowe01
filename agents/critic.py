from __future__ import annotations

import json
import os
from enum import Enum

from langchain_ollama import ChatOllama
from pydantic import BaseModel

from core.maxsat import find_contradictions, solve_maxsat
from core.shapley import compute_shapley_values
from graph.state import PipelineState


class SolverMode(Enum):
    VOTING      = "voting"
    CSP_FLAT    = "csp_flat"
    CSP_SHAPLEY = "csp_shapley"


class Contradiction(BaseModel):
    sub_claim: str
    chunk_id_a: str
    chunk_id_b: str
    reason: str


class CriticOutput(BaseModel):
    contradictions: list[Contradiction]
    reasoning: str  # explains the pre-computed verdict — does NOT decide it


_llm = None


def _get_llm() -> ChatOllama:
    global _llm
    if _llm is None:
        _llm = ChatOllama(
            model=os.getenv("OLLAMA_MODEL", "phi3:mini"),
            base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
            temperature=0,
        )
    return _llm


SYSTEM_PROMPT = """You are a critic in a fact-checking pipeline. The final verdict has already been determined algorithmically — your job is NOT to re-decide it.

Your tasks:
1. Identify contradictions: pairs of constraints about the same sub-claim with opposite polarities (one SUPPORTS, one REFUTES). List each as a Contradiction with the two chunk IDs and a brief reason.
2. Write a short reasoning (2-4 sentences) that explains WHY the algorithmic verdict makes sense given the constraints and the evidence strength. Acknowledge any contradictions or low-confidence evidence.

Be analytical and concise."""


# ── Solver backends ────────────────────────────────────────────────────────────

def _run_csp_shapley(constraints: list[dict]) -> tuple[dict, dict[str, float]]:
    """Two-pass: Shapley first (uses confidence-only MaxSAT internally),
    then final MaxSAT with Shapley-weighted constraints."""
    shapley_values = compute_shapley_values(constraints)
    enriched = [
        {**c, "shapley_weight": max(1e-6, shapley_values.get(c["id"], 1e-6))}
        for c in constraints
    ]
    return solve_maxsat(enriched), shapley_values


def _run_csp_flat(constraints: list[dict]) -> tuple[dict, dict[str, float]]:
    """MaxSAT with confidence-only weights — no Shapley."""
    return solve_maxsat(constraints), {}


def _run_voting(constraints: list[dict]) -> tuple[dict, dict[str, float]]:
    """Confidence-weighted majority vote."""
    from baselines.voting import solve_voting
    return solve_voting(constraints), {}


_SOLVERS = {
    SolverMode.CSP_SHAPLEY: _run_csp_shapley,
    SolverMode.CSP_FLAT:    _run_csp_flat,
    SolverMode.VOTING:      _run_voting,
}


# ── Node ───────────────────────────────────────────────────────────────────────

def critic_node(state: PipelineState, *, mode: SolverMode = SolverMode.CSP_SHAPLEY) -> dict:
    constraints = state["constraints"]

    solver_result, shapley_values = _SOLVERS[mode](constraints)

    score             = solver_result["score"]
    evidence_strength = solver_result["evidence_strength"]
    verdict           = solver_result["verdict"]
    contradictions    = find_contradictions(constraints)

    # Build enriched constraint list; shapley_weight already present for
    # CSP_SHAPLEY (embedded by _run_csp_shapley), set to None for other modes.
    enriched_constraints = []
    for c in solver_result["constraints"]:
        ec = dict(c)
        if mode != SolverMode.CSP_SHAPLEY:
            ec.setdefault("shapley_weight", None)
        enriched_constraints.append(ec)

    llm = _get_llm().with_structured_output(CriticOutput)
    constraints_summary = json.dumps(
        [
            {
                "chunk_id": c["source_chunk_id"],
                "sub_claim": c["sub_claim"],
                "polarity": c["polarity"],
                "confidence": round(c["confidence"], 2),
                "shapley_weight": round(c.get("shapley_weight") or 0.0, 4),
                "weight": round(c.get("weight") or 0.0, 4),
                "explanation": c.get("explanation", ""),
            }
            for c in enriched_constraints
        ],
        indent=2,
    )

    response: CriticOutput = llm.invoke([
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                f"Original claim: \"{state['claim']}\"\n\n"
                f"Mode: {mode.value}\n"
                f"Algorithmic verdict: {verdict} "
                f"(score={score:.3f}, evidence_strength={evidence_strength:.3f})\n\n"
                f"Constraints:\n{constraints_summary}\n\n"
                "Identify contradictions and explain the verdict."
            ),
        },
    ])

    print(f"[Critic/{mode.value}] score={score:.3f}, evidence_strength={evidence_strength:.3f} → verdict={verdict}")
    print(f"[Critic] reasoning: {response.reasoning}")
    if contradictions:
        print(f"[Critic] {len(contradictions)} contradiction(s) found")

    return {
        "score": score,
        "evidence_strength": evidence_strength,
        "verdict": verdict,
        "contradictions": contradictions,
        "reasoning": response.reasoning,
        "constraints": enriched_constraints,
        "selected_constraints": solver_result["selected_constraints"],
        "violated_constraints": solver_result["violated_constraints"],
        "selected_weight": solver_result["selected_weight"],
        "support_weight": solver_result["support_weight"],
        "refute_weight": solver_result["refute_weight"],
        "nei_weight": solver_result["nei_weight"],
        "raw_verdict": solver_result["raw_verdict"],
    }
