import json
import os
from pydantic import BaseModel
from langchain_ollama import ChatOllama
from graph.state import PipelineState


class RetrieverOutput(BaseModel):
    chunk_ids: list[str]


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


SYSTEM_PROMPT = """You are a retrieval assistant in a fact-checking pipeline. Given a sub-claim and a list of evidence chunks, select the 4-5 most relevant chunk IDs that could help verify or refute the sub-claim.

Selection criteria:
- Prioritise chunks that directly address the sub-claim (supporting OR refuting evidence is both useful).
- Also include chunks that provide important context even if they only partially address the sub-claim.
- Return an empty list only if absolutely nothing in the pool is relevant."""


def retriever_node(state: PipelineState) -> dict:
    llm = _get_llm().with_structured_output(RetrieverOutput)
    pool = state["evidence_pool"]
    pool_text = json.dumps(pool, indent=2)
    retrieved: dict[str, list[str]] = {}

    for sub_claim in state["sub_claims"]:
        response: RetrieverOutput = llm.invoke([
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    f"Sub-claim: \"{sub_claim}\"\n\n"
                    f"Evidence pool:\n{pool_text}\n\n"
                    "Which 4-5 chunk IDs are most relevant to verify this sub-claim?"
                ),
            },
        ])
        retrieved[sub_claim] = response.chunk_ids
        print(f"[Retriever] '{sub_claim[:70]}' → {response.chunk_ids}")

    return {"retrieved_evidence": retrieved}
