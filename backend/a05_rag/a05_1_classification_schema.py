from __future__ import annotations

from pydantic import BaseModel, Field


class QueryClassification(BaseModel):
    business_intent: str
    conversation_action: str
    confidence: float = Field(
        ge=0,
        le=1,
    )
    requires_context: bool
    requires_retrieval: bool
    resolved_query: str | None = None
    classifier_source: str
