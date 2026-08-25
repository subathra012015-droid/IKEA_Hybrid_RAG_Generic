from __future__ import annotations

from typing import Any
from pydantic import BaseModel


class AppConfig(BaseModel):
    application: dict[str, Any]
    knowledge_source: dict[str, Any]
    storage: dict[str, Any]
    runtime: dict[str, Any]
    ui: dict[str, Any]


class IngestionConfig(BaseModel):
    request: dict[str, Any]
    extraction: dict[str, Any]
    snapshot: dict[str, Any]


class ValidationConfig(BaseModel):
    faq_validation: dict[str, Any]


class ProcessingConfig(BaseModel):
    chunking: dict[str, Any]


class RetrievalConfig(BaseModel):
    semantic: dict[str, Any]
    bm25: dict[str, Any]
    fusion: dict[str, Any]
    reranking: dict[str, Any]
    focused_retrieval: dict[str, Any]
    comparison_retrieval: dict[str, Any]
    query_embedding_cache: dict[str, Any]


class PerformanceConfig(BaseModel):
    startup: dict[str, Any]
    retrieval: dict[str, Any]
    caching: dict[str, Any]


class ConversationConfig(BaseModel):
    deterministic: dict[str, list[str]]
    reference_patterns: list[str]
    contextual_patterns: list[str]
    semantic_actions: dict[str, dict[str, Any]]
    local_semantic: dict[str, Any]
    llm_fallback: dict[str, Any]


class IntentConfig(BaseModel):
    business_intents: dict[str, dict[str, Any]]
    social_phrases: dict[str, list[str]]


class GenerationConfig(BaseModel):
    fallback: dict[str, Any]
    capability: dict[str, Any]
    source_display: dict[str, Any]
    enumeration: dict[str, Any]
    temperature: float = 0


class LoggingConfig(BaseModel):
    logging: dict[str, Any]


class ProjectConfig(BaseModel):
    app: AppConfig
    ingestion: IngestionConfig
    validation: ValidationConfig
    processing: ProcessingConfig
    retrieval: RetrievalConfig
    performance: PerformanceConfig
    conversation: ConversationConfig
    intents: IntentConfig
    generation: GenerationConfig
    logging: LoggingConfig
