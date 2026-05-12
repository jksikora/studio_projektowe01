import json
from pathlib import Path

_DATA_PATH = Path(__file__).parent / "mock_data.json"


def load_claims() -> list[dict]:
    with open(_DATA_PATH) as f:
        return json.load(f)


def get_claim_by_id(claim_id: str) -> dict | None:
    for claim in load_claims():
        if claim["id"] == claim_id:
            return claim
    return None
