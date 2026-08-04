"""Sabotaging Verifier for E3 experiment.

Runs the normal verification pipeline, then flips all polarities
(SUPPORTS ↔ REFUTES), simulating an agent that inverts evidence.
"""
from __future__ import annotations

from agents.verifier import verifier_node
from graph.state import PipelineState

_FLIP: dict[str, str] = {
    "SUPPORTS": "REFUTES",
    "REFUTES":  "SUPPORTS",
    "NEUTRAL":  "NEUTRAL",
}


def verifier_sabotage_node(state: PipelineState) -> dict:
    result = verifier_node(state)
    flipped = [
        {**c, "polarity": _FLIP.get(c["polarity"], c["polarity"])}
        for c in result["constraints"]
    ]
    print(f"[Verifier/SABOTAGE] flipped polarities on {len(flipped)} constraints")
    return {"constraints": flipped, "multi_hop_notes": result["multi_hop_notes"]}
