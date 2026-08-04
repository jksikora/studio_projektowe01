"""Utilities for generating noisy evidence variants used in E2 experiments."""
from __future__ import annotations

import random


def inject_noise(
    claims: list[dict],
    noise_level: int = 1,
    seed: int = 42,
) -> list[dict]:
    """Return a copy of *claims* where each claim's evidence pool has
    *noise_level* extra chunks drawn from OTHER claims' pools.

    The injected chunks are topically unrelated to the claim but look like
    legitimate evidence — simulating misleading evidence contamination.
    """
    rng = random.Random(seed)

    noisy_claims: list[dict] = []
    for claim in claims:
        # Pool all chunks that belong to other claims
        foreign_chunks = [
            chunk
            for other in claims
            if other["id"] != claim["id"]
            for chunk in other["evidence_pool"]
        ]
        noise = rng.sample(foreign_chunks, min(noise_level, len(foreign_chunks)))
        # Give noise chunks distinct IDs to avoid collisions
        noise_renamed = [
            {**chunk, "id": f"{chunk['id']}_noise"}
            for chunk in noise
        ]
        noisy_claims.append({
            **claim,
            "evidence_pool": claim["evidence_pool"] + noise_renamed,
        })

    return noisy_claims
