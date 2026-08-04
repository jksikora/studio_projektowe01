"""E2 — Noisy evidence experiment: B2 vs M1 under evidence contamination.

Compares CSP-flat (B2) vs CSP+Shapley (M1) on:
  - clean data (0 noise chunks)
  - noisy_1 (1 injected unrelated chunk per claim)
  - noisy_2 (2 injected unrelated chunks per claim)

Tests whether Shapley degrades more slowly than flat CSP when noise is added.

Usage:
    python -m experiments.e2_noisy
    python -m experiments.e2_noisy --save results/e2.json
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
from data.noisy import inject_noise
from evaluation.metrics import compute_all
from graph.pipeline import build_pipeline
from graph.state import make_initial_state

MODES = [SolverMode.CSP_FLAT, SolverMode.CSP_SHAPLEY]
NOISE_LEVELS = [0, 1, 2]
SEED = int(os.getenv("EXPERIMENT_SEED", "42"))


def run_mode_on_claims(mode: SolverMode, claims: list[dict]) -> list[dict]:
    pipeline = build_pipeline(mode=mode)
    results  = []
    for entry in claims:
        try:
            result = pipeline.invoke(make_initial_state(entry["claim"], entry["evidence_pool"]))
            results.append({
                "claim_id":          entry["id"],
                "ground_truth":      entry["verdict"],
                "predicted_verdict": result["verdict"],
                "evidence_strength": result["evidence_strength"],
                "score":             result["score"],
            })
        except Exception as exc:
            print(f"  ERROR [{entry['id']}]: {exc}")
            results.append({
                "claim_id":          entry["id"],
                "ground_truth":      entry["verdict"],
                "predicted_verdict": "ERROR",
                "evidence_strength": 0.0,
                "score":             0.0,
            })
    return results


def main(argv: list[str]) -> None:
    save_path = None
    i = 0
    while i < len(argv):
        if argv[i] == "--save" and i + 1 < len(argv):
            save_path = argv[i + 1]; i += 2
        else:
            i += 1

    base_claims = load_claims()
    print(f"\n=== E2: Noisy Evidence  ({len(base_claims)} claims, seed={SEED}) ===")

    all_results: dict[str, dict] = {}

    for noise_level in NOISE_LEVELS:
        claims = inject_noise(base_claims, noise_level=noise_level, seed=SEED) if noise_level > 0 else base_claims
        variant = f"noisy_{noise_level}" if noise_level > 0 else "clean"
        print(f"\n--- Noise level: {noise_level} ({variant}) ---")
        all_results[variant] = {}
        for mode in MODES:
            print(f"  mode={mode.value} ...")
            all_results[variant][mode.value] = run_mode_on_claims(mode, claims)

    # Print comparison table
    print("\n\n" + "=" * 75)
    print(f"{'Variant':<12} {'Mode':<16} {'Accuracy':>10} {'Macro-F1':>10} {'HR':>8} {'Correct':>9}")
    print("-" * 75)
    for noise_level in NOISE_LEVELS:
        variant = f"noisy_{noise_level}" if noise_level > 0 else "clean"
        for mode in MODES:
            m = compute_all(all_results[variant][mode.value])
            print(f"{variant:<12} {mode.value:<16} {m['accuracy']:>10.3f} {m['macro_f1']:>10.3f} "
                  f"{m['hallucination_rate']:>8.3f} {m['n_correct']:>4}/{m['n_total']:<4}")
    print("=" * 75)

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        with open(save_path, "w") as f:
            json.dump(all_results, f, indent=2)
        print(f"\nResults saved to {save_path}")


if __name__ == "__main__":
    main(sys.argv[1:])
