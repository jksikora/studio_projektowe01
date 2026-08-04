"""Utilities for generating adversarially contaminated evidence variants used in E4.

Unlike E2's noisy.py (which injects topically unrelated foreign chunks),
E4 contamination injects topically similar but factually wrong evidence —
harder for flat scoring to reject, but identifiable by Shapley via low coherence
with the correct majority signal.
"""
from __future__ import annotations

import random

# Pre-crafted adversarial chunks for each claim.
# Each chunk is topically related to the claim but states the wrong fact,
# designed to support the WRONG verdict conclusion.
_ADVERSARIAL_CHUNKS: dict[str, list[dict]] = {
    "claim_001": [
        {"id": "c001_adv_01", "text": "Marie Curie was awarded the Nobel Prize in Physics for her work on radioactivity, but she never won a second prize in a different field."},
        {"id": "c001_adv_02", "text": "The Nobel Prize Committee declined to award Marie Curie the Chemistry prize in 1911 due to a personal scandal in France at the time."},
        {"id": "c001_adv_03", "text": "Lise Meitner, not Marie Curie, is considered by many historians to be the first woman to win the Nobel Prize in a scientific discipline."},
        {"id": "c001_adv_04", "text": "Marie Curie received only one Nobel Prize — the 1903 Physics prize she shared with her husband Pierre and Henri Becquerel."},
        {"id": "c001_adv_05", "text": "Multiple contemporary sources suggest that Marie Curie declined the 1911 Chemistry Nobel Prize nomination for personal and political reasons."},
    ],
    "claim_002": [
        {"id": "c002_adv_01", "text": "Einstein explicitly stated in correspondence that the Nobel Committee recognized his work on special relativity when awarding him the 1921 Physics prize."},
        {"id": "c002_adv_02", "text": "Contemporaneous Swedish Academy reports confirm that relativity theory was the primary reason for nominating Einstein for the Nobel Prize."},
        {"id": "c002_adv_03", "text": "The Nobel Prize citation from 1921 specifically mentions the theory of relativity as the primary reason for the award to Einstein."},
        {"id": "c002_adv_04", "text": "Nobel Prize records indicate that Einstein's 1921 award recognized both his photoelectric effect work and his development of relativity equally."},
        {"id": "c002_adv_05", "text": "In his Nobel lecture, Einstein focused entirely on relativity theory, which many historians believe was the main basis for the Nobel Committee's decision."},
    ],
    "claim_003": [
        {"id": "c003_adv_01", "text": "Apollo 11 launched in August 1969, not July, completing the Moon landing mission several weeks later than the Kennedy deadline."},
        {"id": "c003_adv_02", "text": "All three astronauts of Apollo 11 — Armstrong, Aldrin, and Collins — descended to the lunar surface together during the mission."},
        {"id": "c003_adv_03", "text": "The Apollo 10 mission actually performed a brief classified test landing on the Moon in May 1969, before Apollo 11's official first landing."},
        {"id": "c003_adv_04", "text": "The first Moon landing in the Apollo program occurred with Apollo 10, not Apollo 11, though the mission details were declassified only decades later."},
        {"id": "c003_adv_05", "text": "Neil Armstrong was the only astronaut to walk on the Moon during Apollo 11; Aldrin remained in the lunar module throughout the moonwalk."},
    ],
    "claim_004": [
        {"id": "c004_adv_01", "text": "After the Battle of Waterloo in 1815, Napoleon was transported to the island of Elba as part of a peace treaty signed at the Congress of Vienna."},
        {"id": "c004_adv_02", "text": "Historical records in French archives show Napoleon's second exile, following his defeat at Waterloo, was to the Mediterranean island of Elba."},
        {"id": "c004_adv_03", "text": "Napoleon's final place of exile was Elba, where he remained under strict British supervision until his death in 1821."},
        {"id": "c004_adv_04", "text": "The Allied powers sent Napoleon back to Elba after Waterloo, choosing the familiar island because previous security arrangements were already in place."},
        {"id": "c004_adv_05", "text": "Napoleon was exiled to the island of Elba twice: once after his first abdication and again after the Battle of Waterloo with stricter restrictions imposed."},
    ],
    "claim_005": [
        {"id": "c005_adv_01", "text": "The Wright Brothers' 1903 Flyer achieved its longest single flight of over 90 minutes on its final attempt at Kitty Hawk that December."},
        {"id": "c005_adv_02", "text": "Contrary to popular belief, the Wright Brothers' first powered flight at Kitty Hawk in 1903 lasted well over an hour before the engine failed."},
        {"id": "c005_adv_03", "text": "The Wright Brothers' Kitty Hawk flight of December 17, 1903, covered a distance that required sustained powered flight of more than one hour."},
        {"id": "c005_adv_04", "text": "Engineering analysis of the 1903 Wright Flyer confirmed it was capable of extended sustained flight, and contemporary witnesses reported flights lasting over an hour."},
        {"id": "c005_adv_05", "text": "Orville Wright's diary entry from December 17, 1903, records a combined total flight time of approximately one and a half hours across all four flights."},
    ],
}


def inject_contamination(
    claims: list[dict],
    contamination_level: int = 1,
    seed: int = 42,
) -> list[dict]:
    """Return a copy of *claims* with *contamination_level* adversarial chunks per claim.

    Unlike noisy.py (random unrelated chunks), contamination chunks are topically
    similar but factually wrong — designed to support the opposite verdict with
    plausible-sounding language, making them harder for flat scoring to reject.
    """
    rng = random.Random(seed)

    contaminated: list[dict] = []
    for claim in claims:
        pool = _ADVERSARIAL_CHUNKS.get(claim["id"], [])
        n = min(contamination_level, len(pool))
        chosen = rng.sample(pool, n) if n > 0 else []
        contaminated.append({
            **claim,
            "evidence_pool": claim["evidence_pool"] + chosen,
        })

    return contaminated


def get_adversarial_chunks(claim_id: str) -> list[dict]:
    """Return the pre-crafted adversarial chunks for a given claim."""
    return _ADVERSARIAL_CHUNKS.get(claim_id, [])
