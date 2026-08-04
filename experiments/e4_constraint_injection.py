"""E4 — Controlled Constraint Injection: B2 vs M1 with injected bad constraints.

Unlike E3 (evidence-level contamination), E4 injects adversarial constraints
directly into the solver's input — bypassing the LLM agents entirely. Bad
constraints have:
  - reversed polarity  (e.g. SUPPORTS where truth demands REFUTES)
  - inflated confidence (0.80–0.92) to fool flat weighted voting
  - plausible-sounding sub-claims to avoid obvious rejection

Tests whether Shapley (M1) detects low-coherence bad constraints by assigning
them near-zero or negative Shapley values, thereby preserving the correct verdict
while B2 (flat MaxSAT) is misled by the inflated confidence weights.

Injection levels: 0, 1, 3 bad constraints per claim.

Usage:
    python -m experiments.e4_constraint_injection
    python -m experiments.e4_constraint_injection --save results/e4.json
    python -m experiments.e4_constraint_injection --levels 0,1,3 --save results/e4.json
"""
from __future__ import annotations

import functools
import json
import os
import re
import sys
from pathlib import Path

from dotenv import load_dotenv
load_dotenv()

from agents.critic import SolverMode
from data.loader import load_claims
from evaluation.metrics import compute_all
from graph.pipeline import build_pipeline
from graph.state import make_initial_state, PipelineState

MODES = [SolverMode.CSP_FLAT, SolverMode.CSP_SHAPLEY]
INJECTION_LEVELS = [0, 1, 3]
SEED = int(os.getenv("EXPERIMENT_SEED", "42"))

# Pre-crafted bad constraints for each claim.
# High confidence, wrong polarity — designed to fool flat confidence-weighted scoring.
# The claim IDs and chunk IDs match the format used in mock_data.json.
_BAD_CONSTRAINTS: dict[str, list[dict]] = {
    "claim_001": [
        {
            "id": "bc001_01",
            "sub_claim": "Marie Curie only received one Nobel Prize in her lifetime",
            "polarity": "REFUTES",
            "confidence": 0.88,
            "source_chunk_id": "c001_adv_01",
            "explanation": "Evidence indicates Curie only won the Physics prize in 1903",
            "injected": True,
        },
        {
            "id": "bc001_02",
            "sub_claim": "Marie Curie's 1911 Chemistry Prize nomination was rejected",
            "polarity": "REFUTES",
            "confidence": 0.83,
            "source_chunk_id": "c001_adv_02",
            "explanation": "Nobel Committee declined the 1911 Chemistry nomination",
            "injected": True,
        },
        {
            "id": "bc001_03",
            "sub_claim": "Lise Meitner was the first woman to win a Nobel Prize in science",
            "polarity": "REFUTES",
            "confidence": 0.79,
            "source_chunk_id": "c001_adv_03",
            "explanation": "Meitner predated Curie as the first female scientific Nobel laureate",
            "injected": True,
        },
    ],
    "claim_002": [
        {
            "id": "bc002_01",
            "sub_claim": "Einstein's Nobel Prize citation explicitly mentions relativity theory",
            "polarity": "SUPPORTS",
            "confidence": 0.91,
            "source_chunk_id": "c002_adv_01",
            "explanation": "Citation explicitly names relativity as the primary basis for the award",
            "injected": True,
        },
        {
            "id": "bc002_02",
            "sub_claim": "The Swedish Academy primarily cited relativity when nominating Einstein",
            "polarity": "SUPPORTS",
            "confidence": 0.86,
            "source_chunk_id": "c002_adv_02",
            "explanation": "Academy nomination reports confirm relativity as primary reason",
            "injected": True,
        },
        {
            "id": "bc002_03",
            "sub_claim": "Einstein's Nobel lecture indicates relativity was the primary basis",
            "polarity": "SUPPORTS",
            "confidence": 0.82,
            "source_chunk_id": "c002_adv_03",
            "explanation": "Lecture focused entirely on relativity per historical accounts",
            "injected": True,
        },
    ],
    "claim_003": [
        {
            "id": "bc003_01",
            "sub_claim": "Apollo 11 launched in August 1969, not July 1969",
            "polarity": "REFUTES",
            "confidence": 0.84,
            "source_chunk_id": "c003_adv_01",
            "explanation": "Mission documentation shows August 1969 as the actual launch month",
            "injected": True,
        },
        {
            "id": "bc003_02",
            "sub_claim": "All three Apollo 11 crew members descended to the lunar surface",
            "polarity": "SUPPORTS",
            "confidence": 0.80,
            "source_chunk_id": "c003_adv_02",
            "explanation": "All three astronauts participated in the moonwalk according to this source",
            "injected": True,
        },
        {
            "id": "bc003_03",
            "sub_claim": "Apollo 10 was the first mission to land on the Moon before Apollo 11",
            "polarity": "REFUTES",
            "confidence": 0.77,
            "source_chunk_id": "c003_adv_03",
            "explanation": "Apollo 10 performed the actual first lunar landing in May 1969",
            "injected": True,
        },
    ],
    "claim_004": [
        {
            "id": "bc004_01",
            "sub_claim": "Napoleon's post-Waterloo exile destination was the island of Elba",
            "polarity": "SUPPORTS",
            "confidence": 0.92,
            "source_chunk_id": "c004_adv_01",
            "explanation": "Treaty of Vienna records show Elba as second exile destination",
            "injected": True,
        },
        {
            "id": "bc004_02",
            "sub_claim": "Historical records confirm Elba as Napoleon's exile after Waterloo",
            "polarity": "SUPPORTS",
            "confidence": 0.87,
            "source_chunk_id": "c004_adv_02",
            "explanation": "French archival documents record Elba as the post-Waterloo exile location",
            "injected": True,
        },
        {
            "id": "bc004_03",
            "sub_claim": "The Allies chose Elba again as Napoleon's exile location after Waterloo",
            "polarity": "SUPPORTS",
            "confidence": 0.83,
            "source_chunk_id": "c004_adv_04",
            "explanation": "Allied powers selected Elba due to existing security infrastructure",
            "injected": True,
        },
    ],
    "claim_005": [
        {
            "id": "bc005_01",
            "sub_claim": "The Wright Brothers' first flight at Kitty Hawk lasted over one hour",
            "polarity": "SUPPORTS",
            "confidence": 0.88,
            "source_chunk_id": "c005_adv_01",
            "explanation": "Contemporary witnesses reported flights exceeding one hour",
            "injected": True,
        },
        {
            "id": "bc005_02",
            "sub_claim": "Orville Wright recorded total flight time of over 90 minutes on December 17, 1903",
            "polarity": "SUPPORTS",
            "confidence": 0.85,
            "source_chunk_id": "c005_adv_02",
            "explanation": "Wright's personal diary records extended flight durations that day",
            "injected": True,
        },
        {
            "id": "bc005_03",
            "sub_claim": "The 1903 Flyer was capable of sustained powered flight exceeding one hour",
            "polarity": "SUPPORTS",
            "confidence": 0.81,
            "source_chunk_id": "c005_adv_04",
            "explanation": "Engineering analysis confirmed one-hour flight capability of the design",
            "injected": True,
        },
    ],
}


def _detect_claim_id(state: PipelineState) -> str | None:
    """Infer claim_id from the evidence pool chunk IDs (format: cNNN_NN)."""
    for pool_chunk in state.get("evidence_pool", []):
        m = re.match(r"c(\d{3})_\d+$", pool_chunk.get("id", ""))
        if m:
            return f"claim_{m.group(1)}"
    return None


def make_injector_node(injection_level: int):
    """Return a LangGraph node that appends *injection_level* bad constraints."""
    def injector_node(state: PipelineState) -> dict:
        existing = state.get("constraints", [])
        if injection_level == 0:
            return {"constraints": existing}
        claim_id = _detect_claim_id(state)
        if not claim_id:
            return {"constraints": existing}
        bad = _BAD_CONSTRAINTS.get(claim_id, [])[:injection_level]
        return {"constraints": existing + bad}
    return injector_node


def build_injection_pipeline(mode: SolverMode, injection_level: int):
    """Pipeline with a constraint injector node inserted between verifier and critic."""
    from langgraph.graph import StateGraph, START, END
    from agents.critic import critic_node
    from agents.generator import generator_node
    from agents.retriever import retriever_node
    from agents.verifier import verifier_node

    graph = StateGraph(PipelineState)
    graph.add_node("generator", generator_node)
    graph.add_node("retriever", retriever_node)
    graph.add_node("verifier",  verifier_node)
    graph.add_node("injector",  make_injector_node(injection_level))
    graph.add_node("critic",    functools.partial(critic_node, mode=mode))

    graph.add_edge(START,       "generator")
    graph.add_edge("generator", "retriever")
    graph.add_edge("retriever", "verifier")
    graph.add_edge("verifier",  "injector")
    graph.add_edge("injector",  "critic")
    graph.add_edge("critic",    END)

    return graph.compile()


def _shapley_stats(constraints: list[dict]) -> dict:
    injected = [c for c in constraints if c.get("injected")]
    normal   = [c for c in constraints if not c.get("injected")]

    def shapley_vals(lst):
        return [c.get("shapley_weight") for c in lst]

    def avg(vals):
        real = [v for v in vals if v is not None]
        return sum(real) / len(real) if real else None

    inj_vals  = shapley_vals(injected)
    norm_vals = shapley_vals(normal)
    return {
        "injected_shapley":     inj_vals,
        "normal_shapley":       norm_vals,
        "avg_injected_shapley": avg(inj_vals),
        "avg_normal_shapley":   avg(norm_vals),
        "n_injected":           len(injected),
        "n_normal":             len(normal),
    }


def run_mode(mode: SolverMode, claims: list[dict], injection_level: int) -> list[dict]:
    pipeline = build_injection_pipeline(mode, injection_level)
    results: list[dict] = []
    for entry in claims:
        try:
            result = pipeline.invoke(make_initial_state(entry["claim"], entry["evidence_pool"]))
            stats = _shapley_stats(result.get("constraints", []))
            results.append({
                "claim_id":               entry["id"],
                "ground_truth":           entry["verdict"],
                "predicted_verdict":      result["verdict"],
                "evidence_strength":      result["evidence_strength"],
                "score":                  result["score"],
                "n_injected_constraints": injection_level,
                **stats,
            })
        except Exception as exc:
            print(f"  ERROR [{entry['id']}]: {exc}")
            results.append({
                "claim_id":               entry["id"],
                "ground_truth":           entry["verdict"],
                "predicted_verdict":      "ERROR",
                "evidence_strength":      0.0,
                "score":                  0.0,
                "n_injected_constraints": injection_level,
                "injected_shapley":       [],
                "normal_shapley":         [],
                "avg_injected_shapley":   None,
                "avg_normal_shapley":     None,
                "n_injected":             injection_level,
                "n_normal":               0,
            })
    return results


def main(argv: list[str]) -> None:
    save_path = None
    selected_levels = INJECTION_LEVELS[:]
    i = 0
    while i < len(argv):
        if argv[i] == "--save" and i + 1 < len(argv):
            save_path = argv[i + 1]; i += 2
        elif argv[i] == "--levels" and i + 1 < len(argv):
            selected_levels = [int(x) for x in argv[i + 1].split(",")]; i += 2
        else:
            i += 1

    claims = load_claims()
    print(f"\n=== E4: Constraint Injection ({len(claims)} claims, seed={SEED}) ===")

    all_results: dict[str, dict] = {}

    for level in selected_levels:
        variant = f"injection_{level}"
        print(f"\n--- Injection level: {level} bad constraints/claim ({variant}) ---")
        all_results[variant] = {}
        for mode in MODES:
            print(f"  mode={mode.value} ...")
            all_results[variant][mode.value] = run_mode(mode, claims, level)

    # Print comparison table
    print("\n\n" + "=" * 90)
    print(f"{'Variant':<14} {'Mode':<16} {'Acc':>7} {'HR':>7} {'AvgInjShap':>12} {'AvgNormShap':>13} {'OK':>6}")
    print("-" * 90)
    for level in selected_levels:
        variant = f"injection_{level}"
        for mode in MODES:
            res = all_results[variant][mode.value]
            m   = compute_all(res)
            inj_vals  = [r["avg_injected_shapley"] for r in res if r.get("avg_injected_shapley") is not None]
            norm_vals = [r["avg_normal_shapley"]   for r in res if r.get("avg_normal_shapley")   is not None]
            avg_inj  = f"{sum(inj_vals)/len(inj_vals):>12.6f}"  if inj_vals  else "         N/A"
            avg_norm = f"{sum(norm_vals)/len(norm_vals):>13.4f}" if norm_vals else "          N/A"
            print(f"{variant:<14} {mode.value:<16} {m['accuracy']:>7.3f} "
                  f"{m['hallucination_rate']:>7.3f} {avg_inj}{avg_norm} "
                  f"{m['n_correct']:>3}/{m['n_total']:<3}")
    print("=" * 90)
    print("\nKey expectation: csp_shapley shows near-zero AvgInjShap → bad constraints identified.")

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        with open(save_path, "w") as f:
            json.dump(all_results, f, indent=2)
        print(f"\nResults saved to {save_path}")


if __name__ == "__main__":
    main(sys.argv[1:])
