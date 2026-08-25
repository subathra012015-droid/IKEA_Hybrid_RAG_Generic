"""
Compatibility module.

Conversation resolution is now part of the unified classifier
in a05_2_classifier.py. This ensures deterministic rules,
local semantic classification, and OpenAI fallback all return
the same canonical QueryClassification schema.
"""

from backend.a05_rag.a05_2_classifier import (
    classify_query,
)

__all__ = [
    "classify_query"
]
