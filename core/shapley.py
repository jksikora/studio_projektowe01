from __future__ import annotations

import os
import random
from collections.abc import Callable

from core.maxsat import solve_maxsat


ScoreFn = Callable[[list[dict]], float]


def maxsat_utility(constraints: list[dict]) -> float:
    """Utility function used for Monte Carlo Shapley.

    Returns the absolute net score |support_weight - refute_weight| / total.
    This rewards evidence sets that are coherent in either direction, so
    REFUTES constraints in a REFUTES-dominant set get positive Shapley values
    (and are amplified in pass 2) instead of being clamped to ε.
    """
    if not constraints:
        return 0.0
    return abs(solve_maxsat(constraints)["score"])


def compute_shapley_values(
    constraints: list[dict],
    sample_size: int | None = None,
    seed: int | None = None,
    score_fn: ScoreFn = maxsat_utility,
) -> dict[str, float]:
    """Approximate per-constraint Shapley values with Monte Carlo permutations.

    The utility function is the current pipeline score. For each sampled
    permutation, we accumulate the marginal gain of adding a constraint to the
    prefix seen so far, then average those gains over all samples.
    """
    if not constraints:
        return {}

    if sample_size is None:
        sample_size = int(os.getenv("SHAPLEY_SAMPLES", "500"))

    rng = random.Random(seed if seed is not None else int(os.getenv("SHAPLEY_SEED", "42")))
    ids = [constraint["id"] for constraint in constraints]
    totals = {constraint_id: 0.0 for constraint_id in ids}

    for _ in range(sample_size):
        permutation = constraints[:]
        rng.shuffle(permutation)

        prefix: list[dict] = []
        current_score = score_fn(prefix)

        for constraint in permutation:
            expanded_prefix = prefix + [constraint]
            expanded_score = score_fn(expanded_prefix)
            totals[constraint["id"]] += expanded_score - current_score
            prefix = expanded_prefix
            current_score = expanded_score

    return {constraint_id: totals[constraint_id] / sample_size for constraint_id in ids}