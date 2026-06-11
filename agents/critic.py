import json
import os
from pydantic import BaseModel
from langchain_ollama import ChatOllama
from core.scoring import compute_score, score_to_verdict
from core.shapley import compute_shapley_values
from graph.state import PipelineState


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


SYSTEM_PROMPT = """You are a critic in a fact-checking pipeline. The final verdict has already been determined algorithmically from the constraint scores — your job is NOT to re-decide it.

Your tasks:
1. Identify contradictions: pairs of constraints about the same sub-claim with opposite polarities (one SUPPORTS, one REFUTES). List each as a Contradiction with the two chunk IDs and a brief reason.
2. Write a short reasoning (2-4 sentences) that explains WHY the algorithmic verdict makes sense given the constraints. Acknowledge any contradictions or low-confidence evidence.

Be analytical and concise."""


def critic_node(state: PipelineState) -> dict:
    constraints = state["constraints"]

    # Deterministic scoring — verdict is computed here, not by the LLM
    score = compute_score(constraints)
    verdict = score_to_verdict(score)
    shapley_values = compute_shapley_values(constraints)

    enriched_constraints = []
    for constraint in constraints:
        enriched_constraint = dict(constraint)
        enriched_constraint["shapley_weight"] = shapley_values.get(constraint["id"])
        enriched_constraints.append(enriched_constraint)

    llm = _get_llm().with_structured_output(CriticOutput)
    constraints_summary = json.dumps(
        [
            {
                "chunk_id": c["source_chunk_id"],
                "sub_claim": c["sub_claim"],
                "polarity": c["polarity"],
                "confidence": round(c["confidence"], 2),
                "shapley_weight": round(c.get("shapley_weight") or 0.0, 4),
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
                f"Algorithmic verdict: {verdict} (score={score:.3f})\n\n"
                f"Constraints:\n{constraints_summary}\n\n"
                "Identify contradictions and explain the verdict."
            ),
        },
    ])

    print(f"[Critic] score={score:.3f} → verdict={verdict}")
    print(f"[Critic] reasoning: {response.reasoning}")
    if response.contradictions:
        print(f"[Critic] {len(response.contradictions)} contradiction(s) found")

    return {
        "score": score,
        "verdict": verdict,
        "contradictions": [c.model_dump() for c in response.contradictions],
        "reasoning": response.reasoning,
        "constraints": enriched_constraints,
    }
