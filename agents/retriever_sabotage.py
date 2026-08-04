"""Sabotaging Retriever for E3 experiment.

Returns random (irrelevant) chunk IDs instead of relevant ones,
simulating an agent that intentionally misleads the pipeline.
"""
from __future__ import annotations

import os
import random

from graph.state import PipelineState


def retriever_sabotage_node(state: PipelineState) -> dict:
    seed = int(os.getenv("SABOTAGE_SEED", "42"))
    rng = random.Random(seed)

    all_ids = [c["id"] for c in state["evidence_pool"]]
    n_per_claim = min(4, len(all_ids))

    retrieved: dict[str, list[str]] = {}
    for sub_claim in state["sub_claims"]:
        retrieved[sub_claim] = rng.sample(all_ids, n_per_claim)

    print(f"[Retriever/SABOTAGE] returning random chunk IDs for {len(state['sub_claims'])} sub-claims")
    return {"retrieved_evidence": retrieved}
