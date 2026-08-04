from __future__ import annotations

import os
from collections import Counter


LABELS = ["SUPPORTS", "REFUTES", "NOT ENOUGH INFO"]


def accuracy(results: list[dict]) -> float:
    if not results:
        return 0.0
    correct = sum(1 for r in results if r["predicted_verdict"] == r["ground_truth"])
    return correct / len(results)


def macro_f1(results: list[dict]) -> float:
    """Macro-averaged F1 across SUPPORTS / REFUTES / NOT ENOUGH INFO."""
    if not results:
        return 0.0

    f1s = []
    for label in LABELS:
        tp = sum(1 for r in results if r["predicted_verdict"] == label and r["ground_truth"] == label)
        fp = sum(1 for r in results if r["predicted_verdict"] == label and r["ground_truth"] != label)
        fn = sum(1 for r in results if r["predicted_verdict"] != label and r["ground_truth"] == label)
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall    = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        f1s.append(f1)

    return sum(f1s) / len(f1s)


def hallucination_rate(results: list[dict], threshold: float | None = None) -> float:
    """Fraction of confident predictions that are wrong.

    HR = #{ES > θ  ∧  verdict ≠ ground_truth} / #{ES > θ}

    A system is 'confident' when evidence_strength exceeds the threshold.
    Returns 0.0 when no result crosses the threshold.
    """
    if threshold is None:
        threshold = float(os.getenv("VERDICT_THRESHOLD", "0.3"))

    confident = [r for r in results if r.get("evidence_strength", 0.0) > threshold]
    if not confident:
        return 0.0

    wrong = sum(1 for r in confident if r["predicted_verdict"] != r["ground_truth"])
    return wrong / len(confident)


def compute_all(results: list[dict], threshold: float | None = None) -> dict:
    """Compute accuracy, macro-F1, and hallucination rate in one call."""
    if threshold is None:
        threshold = float(os.getenv("VERDICT_THRESHOLD", "0.3"))

    confident = [r for r in results if r.get("evidence_strength", 0.0) > threshold]
    wrong_confident = [r for r in confident if r["predicted_verdict"] != r["ground_truth"]]

    label_counts = Counter(r["ground_truth"] for r in results)
    pred_counts  = Counter(r["predicted_verdict"] for r in results)

    return {
        "accuracy":           accuracy(results),
        "macro_f1":           macro_f1(results),
        "hallucination_rate": hallucination_rate(results, threshold),
        "n_total":            len(results),
        "n_correct":          sum(1 for r in results if r["predicted_verdict"] == r["ground_truth"]),
        "n_confident":        len(confident),
        "n_confident_wrong":  len(wrong_confident),
        "label_dist_gt":      dict(label_counts),
        "label_dist_pred":    dict(pred_counts),
    }


def print_metrics(metrics: dict, label: str = "") -> None:
    prefix = f"[{label}] " if label else ""
    print(f"{prefix}accuracy={metrics['accuracy']:.3f}  macro-F1={metrics['macro_f1']:.3f}  "
          f"HR={metrics['hallucination_rate']:.3f}  "
          f"({metrics['n_correct']}/{metrics['n_total']} correct, "
          f"{metrics['n_confident_wrong']}/{metrics['n_confident']} confident-wrong)")
