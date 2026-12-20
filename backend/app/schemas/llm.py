"""Structured output schema for the LLM reasoner.

The model is forced (via the API's structured outputs) to answer in exactly this shape.
Field descriptions are sent to the model as part of the JSON schema, so they double as
instructions. Range limits (confidence 0-1) are checked by pydantic after parsing.
"""

from typing import Literal

from pydantic import BaseModel, Field

VerdictLabel = Literal["SAFE", "SUSPICIOUS", "SCAM"]


class LLMReasoning(BaseModel):
    verdict: VerdictLabel = Field(
        description="SCAM if it is clearly fraudulent, SUSPICIOUS if there are real warning "
        "signs but it is not certain, SAFE only if it looks like a genuine opportunity."
    )
    confidence: float = Field(ge=0.0, le=1.0, description="How sure you are, from 0 to 1.")
    red_flags: list[str] = Field(
        description="Short plain-English warning signs found in the message. Empty if none."
    )
    cited_chunk_ids: list[str] = Field(
        description="IDs of the knowledge-base chunks that support your verdict. Only use IDs "
        "given in the input; return an empty list if none of them are relevant."
    )
    explanation: str = Field(
        description="2-4 sentences for a student, in simple English: what this is and what "
        "they should do next."
    )
    company_claimed: str | None = Field(
        description="The company the message claims to hire for, or null if none is named."
    )
