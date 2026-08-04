"""E1 — Main experiment: B1 (voting) vs B2 (CSP flat) vs M1 (CSP + Shapley).

Runs every claim in the dataset through all three solver modes and
prints a comparison table of accuracy, macro-F1, and hallucination rate.

Usage:
    python -m experiments.e1_main
    python -m experiments.e1_main --claims 0,1,2   # subset by index
    python -m experiments.e1_main --save results/e1.json
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

from dotenv import load_dotenv
load_dotenv()

from agents.critic import SolverMode
from data.loader import load_claims
from evaluation.metrics import compute_all, print_metrics
from graph.pipeline import build_pipeline
from graph.state import make_initial_state

MODES = [SolverMode.VOTING, SolverMode.CSP_FLAT, SolverMode.CSP_SHAPLEY]
SEED  = int(os.getenv("EXPERIMENT_SEED", "42"))


def run_mode(mode: SolverMode, claims: list[dict]) -> list[dict]:
    pipeline = build_pipeline(mode=mode)
    results  = []
    for entry in claims:
        print(f"\n  [{mode.value}] claim={entry['id']}")
        try:
            result = pipeline.invoke(make_initial_state(entry["claim"], entry["evidence_pool"]))
            results.append({
                "claim_id":           entry["id"],
                "claim":              entry["claim"],
                "ground_truth":       entry["verdict"],
                "predicted_verdict":  result["verdict"],
                "evidence_strength":  result["evidence_strength"],
                "score":              result["score"],
                "n_constraints":      len(result.get("constraints", [])),
                "n_contradictions":   len(result.get("contradictions", [])),
            })
        except Exception as exc:
            print(f"  ERROR: {exc}")
            results.append({
                "claim_id":          entry["id"],
                "ground_truth":      entry["verdict"],
                "predicted_verdict": "ERROR",
                "evidence_strength": 0.0,
                "score":             0.0,
            })
    return results


def main(argv: list[str]) -> None:
    # Parse args
    save_path = None
    claim_indices: list[int] | None = None
    i = 0
    while i < len(argv):
        if argv[i] == "--save" and i + 1 < len(argv):
            save_path = argv[i + 1]; i += 2
        elif argv[i] == "--claims" and i + 1 < len(argv):
            claim_indices = [int(x) for x in argv[i + 1].split(",")]; i += 2
        else:
            i += 1

    claims = load_claims()
    if claim_indices is not None:
        claims = [claims[idx] for idx in claim_indices]
    print(f"\n=== E1: Main Experiment  ({len(claims)} claims, seed={SEED}) ===")

    all_results: dict[str, list[dict]] = {}
    for mode in MODES:
        print(f"\n--- Mode: {mode.value} ---")
        all_results[mode.value] = run_mode(mode, claims)

    # Print comparison table
    print("\n\n" + "=" * 70)
    print(f"{'Mode':<16} {'Accuracy':>10} {'Macro-F1':>10} {'HR':>8} {'Correct':>9} {'n':>5}")
    print("-" * 70)
    for mode in MODES:
        m = compute_all(all_results[mode.value])
        label = mode.value
        print(f"{label:<16} {m['accuracy']:>10.3f} {m['macro_f1']:>10.3f} "
              f"{m['hallucination_rate']:>8.3f} "
              f"{m['n_correct']:>4}/{m['n_total']:<4} {m['n_total']:>5}")
    print("=" * 70)

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        with open(save_path, "w") as f:
            json.dump(all_results, f, indent=2)
        print(f"\nResults saved to {save_path}")


if __name__ == "__main__":
    main(sys.argv[1:])
