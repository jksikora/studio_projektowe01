from typing import TypedDict


def make_initial_state(claim: str, evidence_pool: list[dict]) -> dict:
    return {
        "claim": claim,
        "evidence_pool": evidence_pool,
        "sub_claims": [],
        "retrieved_evidence": {},
        "constraints": [],
        "selected_constraints": [],
        "violated_constraints": [],
        "multi_hop_notes": [],
        "contradictions": [],
        "selected_weight": 0.0,
        "support_weight": 0.0,
        "refute_weight": 0.0,
        "nei_weight": 0.0,
        "raw_verdict": "",
        "evidence_strength": 0.0,
        "score": 0.0,
        "verdict": "",
        "reasoning": "",
    }


class PipelineState(TypedDict):
    claim: str
    evidence_pool: list[dict]          # [{id, text}, ...] from mock data
    sub_claims: list[str]              # Generator output
    retrieved_evidence: dict           # {sub_claim: [chunk_id, ...]}
    constraints: list[dict]            # Verifier output: list of Constraint dicts
    selected_constraints: list[dict]    # Critic: constraints selected by MaxSAT
    violated_constraints: list[dict]    # Critic: constraints left unsatisfied
    multi_hop_notes: list[str]         # Verifier: cross-chunk inferences per sub-claim
    contradictions: list[dict]         # Critic: [{sub_claim, chunk_a, chunk_b, reason}, ...]
    selected_weight: float             # Critic: selected evidence total weight
    support_weight: float              # Critic: weight assigned to SUPPORTS
    refute_weight: float               # Critic: weight assigned to REFUTES
    nei_weight: float                  # Critic: weight assigned to NOT ENOUGH INFO
    raw_verdict: str                   # Critic: direct MaxSAT verdict
    evidence_strength: float           # MaxSAT strength of the selected verdict
    score: float                       # Deterministic weighted-polarity score in [-1, +1]
    verdict: str                       # SUPPORTS / REFUTES / NOT ENOUGH INFO (from score)
    reasoning: str                     # Critic explanation of the verdict
