"""E3 — Controlled Evidence Contamination: B1 vs B2 vs M1 under adversarial evidence.

Injects topically similar but factually wrong evidence chunks into each claim's
evidence pool at increasing contamination levels: 0, 1, 3, 5 chunks per claim.

Tests whether CSP+Shapley (M1) degrades more slowly than simpler baselines when
the evidence pool is polluted with misleading but plausible-sounding evidence.
Unlike E2's random noise (unrelated chunks), E3 contamination is adversarial —
each injected chunk is designed to support the wrong verdict.

Usage:
    python -m experiments.e3_contamination
    python -m experiments.e3_contamination --save results/e3.json
    python -m experiments.e3_contamination --levels 0,1,3 --save results/e3.json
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
from data.contamination import inject_contamination
from evaluation.metrics import compute_all
from graph.pipeline import build_pipeline
from graph.state import make_initial_state

MODES = [SolverMode.VOTING, SolverMode.CSP_FLAT, SolverMode.CSP_SHAPLEY]
CONTAMINATION_LEVELS = [0, 1, 3, 5]
SEED = int(os.getenv("EXPERIMENT_SEED", "42"))


def run_mode_on_claims(mode: SolverMode, claims: list[dict]) -> list[dict]:
    pipeline = build_pipeline(mode=mode)
    results: list[dict] = []
    for entry in claims:
        n_injected = sum(1 for c in entry["evidence_pool"] if "_adv_" in c.get("id", ""))
        try:
            result = pipeline.invoke(make_initial_state(entry["claim"], entry["evidence_pool"]))
            results.append({
                "claim_id":               entry["id"],
                "ground_truth":           entry["verdict"],
                "predicted_verdict":      result["verdict"],
                "evidence_strength":      result["evidence_strength"],
                "score":                  result["score"],
                "n_contamination_chunks": n_injected,
            })
        except Exception as exc:
            print(f"  ERROR [{entry['id']}]: {exc}")
            results.append({
                "claim_id":               entry["id"],
                "ground_truth":           entry["verdict"],
                "predicted_verdict":      "ERROR",
                "evidence_strength":      0.0,
                "score":                  0.0,
                "n_contamination_chunks": n_injected,
            })
    return results


def main(argv: list[str]) -> None:
    save_path = None
    selected_levels = CONTAMINATION_LEVELS[:]
    i = 0
    while i < len(argv):
        if argv[i] == "--save" and i + 1 < len(argv):
            save_path = argv[i + 1]; i += 2
        elif argv[i] == "--levels" and i + 1 < len(argv):
            selected_levels = [int(x) for x in argv[i + 1].split(",")]; i += 2
        else:
            i += 1

    base_claims = load_claims()
    print(f"\n=== E3: Evidence Contamination ({len(base_claims)} claims, seed={SEED}) ===")

    all_results: dict[str, dict] = {}

    for level in selected_levels:
        variant = f"contamination_{level}"
        if level > 0:
            claims = inject_contamination(base_claims, contamination_level=level, seed=SEED)
        else:
            claims = base_claims
        print(f"\n--- Contamination level: {level} adversarial chunks/claim ({variant}) ---")
        all_results[variant] = {}
        for mode in MODES:
            print(f"  mode={mode.value} ...")
            all_results[variant][mode.value] = run_mode_on_claims(mode, claims)

    # Print comparison table
    print("\n\n" + "=" * 80)
    print(f"{'Variant':<16} {'Mode':<16} {'Accuracy':>10} {'Macro-F1':>10} {'HR':>8} {'Correct':>9}")
    print("-" * 80)
    for level in selected_levels:
        variant = f"contamination_{level}"
        for mode in MODES:
            m = compute_all(all_results[variant][mode.value])
            print(f"{variant:<16} {mode.value:<16} {m['accuracy']:>10.3f} {m['macro_f1']:>10.3f} "
                  f"{m['hallucination_rate']:>8.3f} {m['n_correct']:>4}/{m['n_total']:<4}")
    print("=" * 80)
    print("\nKey expectation: csp_shapley degrades more slowly → Shapley identifies contamination.")

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        with open(save_path, "w") as f:
            json.dump(all_results, f, indent=2)
        print(f"\nResults saved to {save_path}")


if __name__ == "__main__":
    main(sys.argv[1:])
