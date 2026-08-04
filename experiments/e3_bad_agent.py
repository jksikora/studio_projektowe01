"""E3 — Bad agent experiment: B1 vs B2 vs M1 with a sabotaging agent.

Two sabotage variants:
  (a) retriever — returns random/irrelevant chunk IDs
  (b) verifier  — flips all polarities (SUPPORTS ↔ REFUTES)

Metrics: accuracy, hallucination rate, and Shapley contribution of
sabotage-originated constraints vs normal constraints.

Usage:
    python -m experiments.e3_bad_agent
    python -m experiments.e3_bad_agent --sabotage retriever
    python -m experiments.e3_bad_agent --sabotage verifier
    python -m experiments.e3_bad_agent --save results/e3.json
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

from dotenv import load_dotenv
load_dotenv()

from agents.critic import SolverMode
from agents.retriever_sabotage import retriever_sabotage_node
from agents.verifier_sabotage import verifier_sabotage_node
from data.loader import load_claims
from evaluation.metrics import compute_all
from graph.pipeline import build_pipeline
from graph.state import make_initial_state

MODES    = [SolverMode.VOTING, SolverMode.CSP_FLAT, SolverMode.CSP_SHAPLEY]
SABOTAGE_VARIANTS = ["retriever", "verifier"]
SEED = int(os.getenv("EXPERIMENT_SEED", "42"))


def _pipeline_for(mode: SolverMode, sabotage: str):
    if sabotage == "retriever":
        return build_pipeline(mode=mode, retriever_override=retriever_sabotage_node)
    elif sabotage == "verifier":
        return build_pipeline(mode=mode, verifier_override=verifier_sabotage_node)
    else:
        return build_pipeline(mode=mode)


def _avg_shapley_for_constraints(constraints: list[dict]) -> float:
    vals = [c.get("shapley_weight") for c in constraints if c.get("shapley_weight") is not None]
    return sum(vals) / len(vals) if vals else 0.0


def run_mode(mode: SolverMode, sabotage: str, claims: list[dict]) -> list[dict]:
    pipeline = _pipeline_for(mode, sabotage)
    results  = []
    for entry in claims:
        try:
            result = pipeline.invoke(make_initial_state(entry["claim"], entry["evidence_pool"]))
            results.append({
                "claim_id":              entry["id"],
                "ground_truth":          entry["verdict"],
                "predicted_verdict":     result["verdict"],
                "evidence_strength":     result["evidence_strength"],
                "score":                 result["score"],
                "avg_shapley":           _avg_shapley_for_constraints(result.get("constraints", [])),
            })
        except Exception as exc:
            print(f"  ERROR [{entry['id']}]: {exc}")
            results.append({
                "claim_id":          entry["id"],
                "ground_truth":      entry["verdict"],
                "predicted_verdict": "ERROR",
                "evidence_strength": 0.0,
                "score":             0.0,
                "avg_shapley":       0.0,
            })
    return results


def main(argv: list[str]) -> None:
    save_path = None
    selected_sabotage: list[str] = SABOTAGE_VARIANTS[:]
    i = 0
    while i < len(argv):
        if argv[i] == "--save" and i + 1 < len(argv):
            save_path = argv[i + 1]; i += 2
        elif argv[i] == "--sabotage" and i + 1 < len(argv):
            selected_sabotage = [argv[i + 1]]; i += 2
        else:
            i += 1

    claims = load_claims()
    print(f"\n=== E3: Bad Agent  ({len(claims)} claims, seed={SEED}) ===")

    all_results: dict[str, dict] = {}

    for sabotage in selected_sabotage:
        print(f"\n--- Sabotage variant: {sabotage} ---")
        all_results[sabotage] = {}
        for mode in MODES:
            print(f"  mode={mode.value} ...")
            all_results[sabotage][mode.value] = run_mode(mode, sabotage, claims)

    # Print comparison table
    print("\n\n" + "=" * 80)
    print(f"{'Sabotage':<12} {'Mode':<16} {'Accuracy':>10} {'HR':>8} {'AvgShapley':>12} {'Correct':>9}")
    print("-" * 80)
    for sabotage in selected_sabotage:
        for mode in MODES:
            res = all_results[sabotage][mode.value]
            m   = compute_all(res)
            avg_shap = sum(r.get("avg_shapley", 0.0) for r in res) / len(res) if res else 0.0
            print(f"{sabotage:<12} {mode.value:<16} {m['accuracy']:>10.3f} "
                  f"{m['hallucination_rate']:>8.3f} {avg_shap:>12.4f} "
                  f"{m['n_correct']:>4}/{m['n_total']:<4}")
    print("=" * 80)
    print("\nNote: lower AvgShapley for sabotage mode → Shapley correctly down-weights bad agent")

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        with open(save_path, "w") as f:
            json.dump(all_results, f, indent=2)
        print(f"\nResults saved to {save_path}")


if __name__ == "__main__":
    main(sys.argv[1:])
