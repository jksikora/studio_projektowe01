from __future__ import annotations

import os
from collections import defaultdict

from pysat.examples.rc2 import RC2
from pysat.formula import WCNF


_VERDICT_VARS = {
    "SUPPORTS": 1,
    "REFUTES": 2,
    "NOT ENOUGH INFO": 3,
}


def _constraint_weight(constraint: dict) -> float:
    confidence = float(constraint.get("confidence", 0.0) or 0.0)
    shapley_weight = constraint.get("shapley_weight")
    if shapley_weight is None:
        return max(confidence, 1e-6)

    normalized = max(-1.0, min(1.0, float(shapley_weight)))
    adjusted = confidence * max(0.0, 1.0 + normalized)
    return max(adjusted, 1e-6)


def _atom_name(constraint: dict) -> str:
    formal = constraint.get("formal") or constraint.get("formal_atom")
    if formal:
        return str(formal)
    return f"c_{constraint.get('id', '')}"


def _get_var(name: str, var_map: dict[str, int]) -> int:
    if name not in var_map:
        var_map[name] = len(_VERDICT_VARS) + len(var_map) + 1
    return var_map[name]


def find_contradictions(constraints: list[dict]) -> list[dict]:
    grouped: dict[str, list[dict]] = defaultdict(list)
    for constraint in constraints:
        grouped[constraint.get("sub_claim", "")].append(constraint)

    contradictions: list[dict] = []
    for sub_claim, items in grouped.items():
        supports = [item for item in items if item.get("polarity") == "SUPPORTS"]
        refutes = [item for item in items if item.get("polarity") == "REFUTES"]
        for support in supports:
            for refute in refutes:
                contradictions.append(
                    {
                        "sub_claim": sub_claim,
                        "chunk_id_a": support.get("source_chunk_id", ""),
                        "chunk_id_b": refute.get("source_chunk_id", ""),
                        "reason": "Opposite polarities for the same sub-claim.",
                    }
                )

    return contradictions


def solve_maxsat(
    constraints: list[dict],
    threshold: float | None = None,
    weight_scale: int | None = None,
) -> dict:
    if threshold is None:
        threshold = float(os.getenv("VERDICT_THRESHOLD", "0.3"))
    if weight_scale is None:
        weight_scale = int(os.getenv("MAXSAT_WEIGHT_SCALE", "1000"))

    total_weight = 0.0
    atom_vars: dict[str, int] = {}

    wcnf = WCNF()
    support_var = _VERDICT_VARS["SUPPORTS"]
    refute_var = _VERDICT_VARS["REFUTES"]
    nei_var = _VERDICT_VARS["NOT ENOUGH INFO"]

    # Exactly one final verdict.
    wcnf.append([support_var, refute_var, nei_var])
    wcnf.append([-support_var, -refute_var])
    wcnf.append([-support_var, -nei_var])
    wcnf.append([-refute_var, -nei_var])

    weighted_constraints: list[dict] = []
    for constraint in constraints:
        polarity = constraint.get("polarity", "NEUTRAL")

        weight = _constraint_weight(constraint)
        total_weight += weight
        clause_weight = max(int(round(weight * weight_scale)), 1)
        atom_name = _atom_name(constraint)
        atom_var = _get_var(atom_name, atom_vars)

        # Directional evidence forces the matching verdict variable.
        # NEUTRAL has no direction: add only the soft preference clause so it
        # contributes to evidence_strength without blocking SUPPORTS/REFUTES.
        if polarity in _VERDICT_VARS:
            wcnf.append([-atom_var, _VERDICT_VARS[polarity]])
        wcnf.append([atom_var], weight=clause_weight)
        weighted_constraints.append(
            {
                **constraint,
                "formal": atom_name,
                "atom_var": atom_var,
                "weight": weight,
            }
        )

    with RC2(wcnf) as solver:
        model = solver.compute()

    model_set = set(model or [])
    raw_verdict = "NOT ENOUGH INFO"
    if support_var in model_set:
        raw_verdict = "SUPPORTS"
    elif refute_var in model_set:
        raw_verdict = "REFUTES"

    selected_constraints: list[dict] = []
    violated_constraints: list[dict] = []
    satisfied_weight = 0.0
    support_weight = 0.0
    refute_weight = 0.0
    nei_weight = 0.0

    for constraint in weighted_constraints:
        atom_var = int(constraint["atom_var"])
        weight = float(constraint["weight"])
        selected = atom_var in model_set
        enriched = {**constraint, "selected": selected}
        if selected:
            selected_constraints.append(enriched)
            satisfied_weight += weight
            polarity = enriched.get("polarity", "NEUTRAL")
            if polarity == "SUPPORTS":
                support_weight += weight
            elif polarity == "REFUTES":
                refute_weight += weight
            else:
                nei_weight += weight
        else:
            violated_constraints.append(enriched)

    # Use RAW polarity totals (all constraints) so REFUTES evidence is never silently discarded.
    # When MaxSAT picks SUPPORTS it forces all REFUTES atoms off; counting only selected weights
    # would make refute_weight=0 and bias every verdict toward SUPPORTS.
    raw_support = sum(c["weight"] for c in weighted_constraints if c.get("polarity") == "SUPPORTS")
    raw_refute  = sum(c["weight"] for c in weighted_constraints if c.get("polarity") == "REFUTES")

    score             = (raw_support - raw_refute) / total_weight if total_weight > 1e-9 else 0.0
    evidence_strength = max(raw_support, raw_refute) / total_weight if total_weight > 1e-9 else 0.0

    if score >= threshold:
        verdict = "SUPPORTS"
    elif score <= -threshold:
        verdict = "REFUTES"
    else:
        verdict = "NOT ENOUGH INFO"

    return {
        "score": score,
        "evidence_strength": evidence_strength,
        "raw_verdict": raw_verdict,
        "verdict": verdict,
        "total_weight": total_weight,
        "selected_weight": satisfied_weight,
        "support_weight": raw_support,
        "refute_weight": raw_refute,
        "nei_weight": sum(c["weight"] for c in weighted_constraints
                          if c.get("polarity") not in ("SUPPORTS", "REFUTES")),
        "constraints": weighted_constraints,
        "selected_constraints": selected_constraints,
        "violated_constraints": violated_constraints,
    }