import os
from pydantic import BaseModel
from langchain_ollama import ChatOllama
from graph.state import PipelineState


class GeneratorOutput(BaseModel):
    sub_claims: list[str]


_llm = None


def _get_llm() -> ChatOllama:
    global _llm
    if _llm is None:
        _llm = ChatOllama(
            model=os.getenv("OLLAMA_MODEL", "phi3:mini"),
            base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
            temperature=0,
        )
    return _llm


SYSTEM_PROMPT = """You are a fact-checking specialist. Decompose a claim into 2–4 specific, falsifiable sub-claims that test only the DISTINCT VERIFIABLE ATTRIBUTES explicitly stated in the claim.

WHAT TO TEST — only the specific values the claim asserts:
- Location:  "exiled to Elba"      → "the destination was Elba specifically, not another island"
- Date/year: "won in 1921"         → "this happened specifically in 1921, not a different year"
- Reason:    "prize for relativity" → "the prize was awarded for relativity specifically, not another discovery"
- Quantity:  "lasted over an hour" → "the duration exceeded one hour"
- Name:      "pilot was Orville"   → "the pilot was Orville Wright, not Wilbur"

DO NOT generate sub-claims for:
- Whether famous people existed (Einstein, Napoleon, Curie — treat as given)
- Whether famous events occurred (battles, moon landing, Nobel Prize ceremony — treat as given)
- Generic category membership ("Einstein won some prize", "Napoleon was exiled somewhere")
- Anything not stated explicitly in the claim

EXAMPLES:

Claim: "Einstein won the Nobel Prize in Physics for his theory of relativity"
BAD:  "Einstein was a physicist", "Einstein won a Nobel Prize", "Einstein developed relativity"
GOOD: 1. "Einstein's Nobel Prize was awarded specifically for his theory of relativity, not another discovery"
      2. "The Nobel Prize Einstein received was in Physics, not in another category"

Claim: "Napoleon was exiled to the island of Elba after his defeat at the Battle of Waterloo"
BAD:  "Napoleon existed", "There was a Battle of Waterloo", "Napoleon was defeated"
GOOD: 1. "Napoleon was exiled specifically to Elba, not to another location such as Saint Helena"
      2. "Napoleon's island exile occurred after the Battle of Waterloo, not before it"

Claim: "The Wright Brothers' first powered flight lasted over one hour at Kitty Hawk"
BAD:  "The Wright Brothers flew an airplane", "They were aviation pioneers"
GOOD: 1. "The Wright Brothers' first powered flight lasted more than one hour (not seconds or minutes)"
      2. "The flight took place at Kitty Hawk specifically"

Produce the MINIMUM number of sub-claims needed — if only one attribute could be wrong, produce one sub-claim."""


def generator_node(state: PipelineState) -> dict:
    llm = _get_llm().with_structured_output(GeneratorOutput)
    claim = state["claim"]
    response: GeneratorOutput = llm.invoke([
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Decompose the following claim into atomic sub-claims:\n\n\"{claim}\""},
    ])
    print(f"[Generator] {len(response.sub_claims)} sub-claims:")
    for i, sc in enumerate(response.sub_claims, 1):
        print(f"  {i}. {sc}")
    return {"sub_claims": response.sub_claims}
