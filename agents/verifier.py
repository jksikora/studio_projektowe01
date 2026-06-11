import json
import os
import uuid
from pydantic import BaseModel, Field
from typing import Literal
from langchain_ollama import ChatOllama
from core.constraint import Constraint
from graph.state import PipelineState


class ChunkVerdict(BaseModel):
    chunk_id: str
    reasoning_steps: list[str]   # chain-of-thought before the verdict
    polarity: Literal["SUPPORTS", "REFUTES", "NEUTRAL"]
    confidence: float = Field(ge=0.0, le=1.0)
    explanation: str             # one-line summary tied to the reasoning


class VerifierOutput(BaseModel):
    verdicts: list[ChunkVerdict]
    multi_hop_note: str | None = None  # cross-chunk inference, if any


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


SYSTEM_PROMPT = """You are a verifier in a fact-checking pipeline. You receive a sub-claim and several evidence chunks at once.

For EACH chunk produce a verdict object with:
1. reasoning_steps — a list of 2-4 short reasoning steps you follow before reaching a conclusion (think step by step).
2. polarity — SUPPORTS, REFUTES, or NEUTRAL toward the sub-claim.
3. confidence — a float in [0.0, 1.0] grounded in your reasoning (1.0 = the evidence directly and unambiguously addresses the sub-claim, 0.0 = completely unrelated).
4. explanation — one sentence summarising why.

Additionally, if two or more chunks together imply something that neither implies alone (multi-hop inference), describe it in multi_hop_note. Otherwise set it to null.

Be strict: only mark SUPPORTS or REFUTES if the evidence directly and clearly addresses the sub-claim."""


def verifier_node(state: PipelineState) -> dict:
    llm = _get_llm().with_structured_output(VerifierOutput)
    pool_index: dict[str, str] = {c["id"]: c["text"] for c in state["evidence_pool"]}
    constraints: list[dict] = []
    multi_hop_notes: list[str] = []

    for sub_claim, chunk_ids in state["retrieved_evidence"].items():
        chunks = [
            {"id": cid, "text": pool_index[cid]}
            for cid in chunk_ids
            if cid in pool_index
        ]
        if not chunks:
            continue

        chunks_json = json.dumps(chunks, indent=2)
        response: VerifierOutput = llm.invoke([
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    f"Sub-claim: \"{sub_claim}\"\n\n"
                    f"Evidence chunks:\n{chunks_json}\n\n"
                    "Produce a verdict for each chunk, then set multi_hop_note if applicable."
                ),
            },
        ])

        for verdict in response.verdicts:
            chunk_text = pool_index.get(verdict.chunk_id, "")
            constraint = Constraint(
                id=str(uuid.uuid4())[:8],
                source_chunk_id=verdict.chunk_id,
                natural_language=chunk_text,
                polarity=verdict.polarity,
                confidence=verdict.confidence,
                sub_claim=sub_claim,
                reasoning_steps=verdict.reasoning_steps,
                explanation=verdict.explanation,
            )
            constraints.append(constraint.model_dump())
            print(
                f"[Verifier] chunk={verdict.chunk_id} → {verdict.polarity} "
                f"(conf={verdict.confidence:.2f}) | {verdict.explanation}"
            )

        if response.multi_hop_note:
            multi_hop_notes.append(f"[{sub_claim[:50]}] {response.multi_hop_note}")
            print(f"[Verifier] multi-hop: {response.multi_hop_note}")

    return {"constraints": constraints, "multi_hop_notes": multi_hop_notes}
