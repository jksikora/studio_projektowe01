from pydantic import BaseModel, Field
from typing import Literal


class Constraint(BaseModel):
    id: str
    source_chunk_id: str
    natural_language: str
    polarity: Literal["SUPPORTS", "REFUTES", "NEUTRAL"]
    confidence: float = Field(ge=0.0, le=1.0)
    sub_claim: str
    reasoning_steps: list[str] = Field(default_factory=list)
    explanation: str = ""
    shapley_weight: float | None = None
    formal: str | None = None
