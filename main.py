import sys
from dotenv import load_dotenv
load_dotenv()

from data.loader import load_claims
from graph.pipeline import build_pipeline

RESET = "\033[0m"
GREEN = "\033[32m"
RED = "\033[31m"
YELLOW = "\033[33m"
CYAN = "\033[36m"
DIM = "\033[2m"
BOLD = "\033[1m"

VERDICT_COLOR = {
    "SUPPORTS": GREEN,
    "REFUTES": RED,
    "NOT ENOUGH INFO": YELLOW,
}

POLARITY_COLOR = {
    "SUPPORTS": GREEN,
    "REFUTES": RED,
    "NEUTRAL": DIM,
}


def print_constraints(constraints: list[dict], verbose: bool) -> None:
    for c in constraints:
        pol_color = POLARITY_COLOR.get(c["polarity"], RESET)
        shapley = c.get("shapley_weight")
        shapley_part = f" shap={shapley:+.4f}" if shapley is not None else ""
        line = (
            f"    {DIM}[{c['source_chunk_id']}]{RESET} "
            f"{pol_color}{c['polarity']:8}{RESET} "
            f"conf={c['confidence']:.2f}{shapley_part}  {DIM}{c.get('explanation', '')}{RESET}"
        )
        print(line)
        if verbose and c.get("reasoning_steps"):
            for step in c["reasoning_steps"]:
                print(f"        {DIM}• {step}{RESET}")


def run(claim_index: int | None = None, verbose: bool = False) -> None:
    claims = load_claims()
    if claim_index is not None:
        claims = [claims[claim_index]]

    pipeline = build_pipeline()

    for entry in claims:
        print(f"\n{'='*70}")
        print(f"{BOLD}Claim [{entry['id']}]:{RESET} {entry['claim']}")
        print(f"Ground truth: {entry['verdict']}")
        print("=" * 70)

        result = pipeline.invoke({
            "claim": entry["claim"],
            "evidence_pool": entry["evidence_pool"],
            "sub_claims": [],
            "retrieved_evidence": {},
            "constraints": [],
            "multi_hop_notes": [],
            "contradictions": [],
            "evidence_strength": 0.0,
            "score": 0.0,
            "verdict": "",
            "reasoning": "",
        })

        color = VERDICT_COLOR.get(result["verdict"], RESET)
        match = result["verdict"] == entry["verdict"]
        match_str = f"{GREEN}✓ CORRECT{RESET}" if match else f"{RED}✗ WRONG{RESET}"
        score = result.get("score", 0.0)
        score_bar = _score_bar(score)

        print(f"\n{BOLD}--- Summary ---{RESET}")
        print(f"  Verdict:      {color}{result['verdict']}{RESET}  {match_str}")
        print(f"  Score:        {score:+.3f}  {score_bar}")
        if result.get("evidence_strength") is not None:
            print(f"  Evidence:    {result['evidence_strength']:.3f}")
        print(f"  Reasoning:    {result['reasoning']}")
        print(f"  Sub-claims:   {len(result['sub_claims'])}")
        print(f"  Constraints:  {len(result['constraints'])}")
        print(f"  Contradictions: {len(result['contradictions'])}")

        if result.get("multi_hop_notes"):
            print(f"\n{BOLD}--- Multi-hop notes ---{RESET}")
            for note in result["multi_hop_notes"]:
                print(f"  {CYAN}{note}{RESET}")

        if result["contradictions"]:
            print(f"\n{BOLD}--- Contradictions ---{RESET}")
            for con in result["contradictions"]:
                print(
                    f"  {RED}↯{RESET} {DIM}{con['chunk_id_a']} vs {con['chunk_id_b']}{RESET}"
                    f" | {con['reason']}"
                )

        print(f"\n{BOLD}--- Constraints ({len(result['constraints'])}) ---{RESET}")
        print_constraints(result["constraints"], verbose)


def _score_bar(score: float, width: int = 20) -> str:
    mid = width // 2
    filled = round(score * mid)
    bar = ["-"] * width
    bar[mid] = "|"
    if filled > 0:
        for i in range(mid, min(mid + filled, width)):
            bar[i] = GREEN + "█" + RESET
    elif filled < 0:
        for i in range(max(0, mid + filled), mid):
            bar[i] = RED + "█" + RESET
    return "[" + "".join(bar) + "]"


if __name__ == "__main__":
    args = sys.argv[1:]
    verbose = "--verbose" in args or "-v" in args
    args = [a for a in args if a not in ("--verbose", "-v")]
    index = int(args[0]) if args else None
    run(index, verbose=verbose)
