import os

_POLARITY_WEIGHT = {"SUPPORTS": 1.0, "REFUTES": -1.0, "NEUTRAL": 0.0}


def compute_score(constraints: list[dict]) -> float:
    """Weighted-average polarity score in [-1, +1].

    Numerator:   sum(confidence × polarity_weight)
    Denominator: sum(confidence)   (i.e. a confidence-weighted mean)

    Returns 0.0 if there are no constraints or total confidence is zero.
    """
    numerator = sum(
        c["confidence"] * _POLARITY_WEIGHT.get(c["polarity"], 0.0)
        for c in constraints
    )
    denominator = sum(c["confidence"] for c in constraints)
    if denominator < 1e-9:
        return 0.0
    return numerator / denominator


def score_to_verdict(score: float) -> str:
    """Map a score in [-1, +1] to a verdict label.

    Threshold is read from VERDICT_THRESHOLD env var (default 0.3).
    """
    threshold = float(os.getenv("VERDICT_THRESHOLD", "0.3"))
    if score > threshold:
        return "SUPPORTS"
    if score < -threshold:
        return "REFUTES"
    return "NOT ENOUGH INFO"
