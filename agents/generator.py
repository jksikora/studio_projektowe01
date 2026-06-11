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


SYSTEM_PROMPT = """You are a fact-checking assistant. Your task is to decompose a complex claim into 4-6 atomic, independently verifiable sub-claims.

Rules:
- Each sub-claim must be a single, concrete statement that can be verified independently.
- Cover every distinct factual assertion in the original claim — do not merge multiple facts into one sub-claim.
- Do not add sub-claims that are not implied by the original claim.
- Keep sub-claims short and specific."""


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
