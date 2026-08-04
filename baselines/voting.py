from __future__ import annotations

import os


def solve_voting(constraints: list[dict]) -> dict:
    """Confidence-weighted majority vote over constraint polarities.

    Returns a dict with the same keys as solve_maxsat() so that
    experiment code can swap the two solvers interchangeably.
    """
    threshold = float(os.getenv("VERDICT_THRESHOLD", "0.3"))

    support_weight = sum(
        max(float(c.get("confidence", 0.0) or 0.0), 1e-6)
        for c in constraints if c.get("polarity") == "SUPPORTS"
    )
    refute_weight = sum(
        max(float(c.get("confidence", 0.0) or 0.0), 1e-6)
        for c in constraints if c.get("polarity") == "REFUTES"
    )
    nei_weight = sum(
        max(float(c.get("confidence", 0.0) or 0.0), 1e-6)
        for c in constraints if c.get("polarity") not in ("SUPPORTS", "REFUTES")
    )
    total_weight = support_weight + refute_weight + nei_weight

    score = (support_weight - refute_weight) / total_weight if total_weight > 1e-9 else 0.0
    dominant_weight = max(support_weight, refute_weight)
    evidence_strength = dominant_weight / total_weight if total_weight > 1e-9 else 0.0

    if score >= threshold:
        verdict = "SUPPORTS"
    elif score <= -threshold:
        verdict = "REFUTES"
    else:
        verdict = "NOT ENOUGH INFO"

    raw_verdict = verdict

    weighted_constraints = [
        {**c, "weight": max(float(c.get("confidence", 0.0) or 0.0), 1e-6)}
        for c in constraints
    ]

    return {
        "score": score,
        "evidence_strength": evidence_strength,
        "raw_verdict": raw_verdict,
        "verdict": verdict,
        "total_weight": total_weight,
        "selected_weight": total_weight,
        "support_weight": support_weight,
        "refute_weight": refute_weight,
        "nei_weight": nei_weight,
        "constraints": weighted_constraints,
        "selected_constraints": [{**c, "selected": True} for c in weighted_constraints],
        "violated_constraints": [],
    }
