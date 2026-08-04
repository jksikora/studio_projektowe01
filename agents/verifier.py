import json
import math
import os
import re
import uuid
from typing import Literal

from langchain_ollama import ChatOllama
from pydantic import BaseModel, Field, ValidationError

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
            logprobs=True,
            top_logprobs=5,
            num_predict=1024,
            format="json",
        )
    return _llm


SYSTEM_PROMPT = """You are a verifier in a fact-checking pipeline. You receive a sub-claim and several evidence chunks at once.

For EACH chunk produce a verdict object with these EXACT keys:
- chunk_id   (string)  : copy the "id" field from the input chunk exactly as-is (e.g. "c002_03")
- reasoning_steps (array of strings) : 2-4 short reasoning steps before reaching a conclusion
- polarity   (string)  : exactly one of "SUPPORTS", "REFUTES", or "NEUTRAL" toward the sub-claim
- confidence (float)   : 0.0–1.0 grounded in your reasoning (1.0 = directly and unambiguously addresses the sub-claim, 0.0 = completely unrelated)
- explanation (string) : one sentence summarising why

Return JSON in this exact shape:
{
  "verdicts": [
    {
      "chunk_id": "<id from input chunk>",
      "reasoning_steps": ["step 1", "step 2"],
      "polarity": "SUPPORTS",
      "confidence": 0.85,
      "explanation": "..."
    }
  ],
  "multi_hop_note": null
}

If two or more chunks together imply something that neither implies alone, set multi_hop_note to a string describing it. Otherwise null.
Be strict: only mark SUPPORTS or REFUTES if the evidence directly and clearly addresses the sub-claim."""


def _tokenized_text_and_spans(message) -> tuple[str, list[tuple[int, int, float]]]:
    logprobs = getattr(message, "response_metadata", {}).get("logprobs", [])
    text_parts: list[str] = []
    spans: list[tuple[int, int, float]] = []
    cursor = 0
    for entry in logprobs:
        token = entry.token
        start = cursor
        cursor += len(token)
        text_parts.append(token)
        spans.append((start, cursor, entry.logprob))
    return "".join(text_parts), spans


def _confidence_for_span(spans: list[tuple[int, int, float]], start: int, end: int) -> float:
    covered_logprobs: list[float] = []
    for token_start, token_end, logprob in spans:
        if token_end <= start:
            continue
        if token_start >= end:
            break
        covered_logprobs.append(logprob)

    if not covered_logprobs:
        return 0.5

    avg_logprob = sum(covered_logprobs) / len(covered_logprobs)
    confidence = math.exp(avg_logprob)
    return max(0.0, min(1.0, confidence))


def _confidence_from_response(message, label: str, search_start: int) -> tuple[float, int]:
    content = message.content
    _, spans = _tokenized_text_and_spans(message)
    label_start = content.find(label, search_start)
    if label_start == -1:
        return 0.5, search_start
    label_end = label_start + len(label)
    confidence = _confidence_for_span(spans, label_start, label_end)
    return confidence, label_end


def _parse_verifier_output(llm: ChatOllama, message_content: str, sub_claim: str, chunks_json: str) -> VerifierOutput:
    try:
        return VerifierOutput.model_validate_json(message_content)
    except (ValidationError, ValueError):
        pass

    # Correction retry: the model used wrong field names or produced invalid JSON.
    correction = llm.invoke([
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                f"Sub-claim: \"{sub_claim}\"\n\n"
                f"Evidence chunks:\n{chunks_json}\n\n"
                "Return valid JSON exactly matching the schema above. "
                "The key for each chunk's identifier MUST be \"chunk_id\" (not \"claim\" or any other name). "
                "Use the \"id\" value from each input chunk as the \"chunk_id\" value."
            ),
        },
    ])
    return VerifierOutput.model_validate_json(correction.content)


def verifier_node(state: PipelineState) -> dict:
    llm = _get_llm()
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
        message = llm.invoke([
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    f"Sub-claim: \"{sub_claim}\"\n\n"
                    f"Evidence chunks:\n{chunks_json}\n\n"
                    "Return valid JSON with keys verdicts and multi_hop_note."
                ),
            },
        ])

        response = _parse_verifier_output(llm, message.content, sub_claim, chunks_json)
        _, spans = _tokenized_text_and_spans(message)

        search_cursor = 0
        for verdict in response.verdicts:
            chunk_text = pool_index.get(verdict.chunk_id, "")
            confidence = verdict.confidence
            label_start = message.content.find(verdict.polarity, search_cursor)
            if label_start != -1:
                confidence = _confidence_for_span(spans, label_start, label_start + len(verdict.polarity))
                search_cursor = label_start + len(verdict.polarity)
            confidence = max(0.05, min(1.0, confidence))

            constraint = Constraint(
                id=str(uuid.uuid4())[:8],
                source_chunk_id=verdict.chunk_id,
                natural_language=chunk_text,
                polarity=verdict.polarity,
                confidence=confidence,
                sub_claim=sub_claim,
                reasoning_steps=verdict.reasoning_steps,
                explanation=verdict.explanation,
                formal=f"c_{uuid.uuid4().hex[:8]}",
            )
            constraints.append(constraint.model_dump())
            print(
                f"[Verifier] chunk={verdict.chunk_id} → {verdict.polarity} "
                f"(conf={confidence:.2f}) | {verdict.explanation}"
            )

        if response.multi_hop_note:
            multi_hop_notes.append(f"[{sub_claim[:50]}] {response.multi_hop_note}")
            print(f"[Verifier] multi-hop: {response.multi_hop_note}")

    return {"constraints": constraints, "multi_hop_notes": multi_hop_notes}
