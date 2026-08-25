from __future__ import annotations

import re
from functools import lru_cache

import numpy as np
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field

from backend.a01_config.a01_1_settings import (
    settings,
)
from backend.a01_config.a01_3_config_loader import (
    get_config,
    load_prompt,
)
from backend.a05_rag.a05_1_classification_schema import (
    QueryClassification,
)


class LLMClassification(BaseModel):
    business_intent: str
    conversation_action: str
    confidence: float = Field(
        ge=0,
        le=1,
    )
    requires_context: bool
    requires_retrieval: bool
    resolved_query: str | None = None


def _normalize(
    text: str,
) -> str:
    return (
        re.sub(
            r"\s+",
            " ",
            text.strip(),
        )
        .lower()
        .rstrip(
            " .!?;"
        )
    )


@lru_cache(maxsize=1)
def _local_model():
    cfg = (
        get_config()
        .conversation
        .local_semantic
    )

    if not cfg.get(
        "enabled",
        True,
    ):
        return None

    try:
        from sentence_transformers import (
            SentenceTransformer,
        )

        return SentenceTransformer(
            cfg[
                "model_name"
            ]
        )

    except Exception:
        return None


@lru_cache(maxsize=2)
def _prototype_vectors(
    kind: str,
):
    model = _local_model()

    if model is None:
        return {}

    cfg = get_config()

    if kind == "intent":
        definitions = {
            key: value[
                "description"
            ]
            for (
                key,
                value,
            ) in (
                cfg.intents
                .business_intents
                .items()
            )
        }
    else:
        definitions = {
            key: value[
                "description"
            ]
            for (
                key,
                value,
            ) in (
                cfg.conversation
                .semantic_actions
                .items()
            )
        }

    return {
        key: model.encode(
            value,
            convert_to_numpy=True,
        )
        for (
            key,
            value,
        ) in definitions.items()
    }


def _best_semantic_label(
    text: str,
    kind: str,
) -> tuple[
    str | None,
    float,
]:
    model = _local_model()
    vectors = _prototype_vectors(
        kind
    )

    if (
        model is None
        or not vectors
    ):
        return (
            None,
            0.0,
        )

    query_vector = model.encode(
        text,
        convert_to_numpy=True,
    )

    query_norm = (
        np.linalg.norm(
            query_vector
        )
        or 1.0
    )

    best_label = None
    best_score = -1.0

    for (
        label,
        vector,
    ) in vectors.items():
        denominator = (
            query_norm
            * (
                np.linalg.norm(
                    vector
                )
                or 1.0
            )
        )

        score = float(
            np.dot(
                query_vector,
                vector,
            )
            / denominator
        )

        if (
            score
            > best_score
        ):
            best_label = label
            best_score = score

    return (
        best_label,
        best_score,
    )


def _deterministic_action(
    query: str,
) -> str | None:
    cfg = get_config().conversation
    normalized = _normalize(
        query
    )

    for label in (
        "confirm",
        "continue",
        "reject",
    ):
        configured = {
            value.lower()
            for value in (
                cfg.deterministic
                .get(
                    label,
                    [],
                )
            )
        }

        if normalized in configured:
            return label

    for pattern in (
        cfg.reference_patterns
    ):
        if re.search(
            pattern,
            normalized,
        ):
            return (
                "option_selection"
            )

    for pattern in (
        cfg.contextual_patterns
    ):
        if re.search(
            pattern,
            normalized,
        ):
            return "contextual"

    return None


def _social_intent(
    query: str,
) -> str | None:
    normalized = _normalize(
        query
    )

    phrases = (
        get_config()
        .intents
        .social_phrases
    )

    greetings = {
        value.lower()
        for value in (
            phrases.get(
                "greetings",
                [],
            )
        )
    }

    thanks = {
        value.lower()
        for value in (
            phrases.get(
                "thanks",
                [],
            )
        )
    }

    if (
        normalized in greetings
        or normalized in thanks
    ):
        return "social"

    return None


def _format_history(
    history: list[dict],
) -> str:
    limit = int(
        get_config()
        .app
        .runtime[
            "history_messages_for_resolution"
        ]
    )

    recent = history[
        -limit:
    ]

    return "\n".join(
        (
            f"{item.get('role', '').upper()}: "
            f"{item.get('content', '')}"
        )
        for item in recent
        if item.get(
            "content"
        )
    )


def _llm_fallback(
    query: str,
    history: list[dict],
) -> QueryClassification:
    cfg = get_config()

    if not settings.openai_api_key:
        return QueryClassification(
            business_intent="factual",
            conversation_action="standalone",
            confidence=0.4,
            requires_context=False,
            requires_retrieval=True,
            resolved_query=query,
            classifier_source=(
                "fallback_without_api"
            ),
        )

    model = ChatOpenAI(
        model=settings.openai_chat_model,
        api_key=settings.openai_api_key,
        temperature=0,
    ).with_structured_output(
        LLMClassification
    )

    intent_definitions = "\n".join(
        (
            f"- {name}: "
            f"{metadata['description']}"
        )
        for (
            name,
            metadata,
        ) in (
            cfg.intents
            .business_intents
            .items()
        )
    )

    action_definitions = "\n".join(
        (
            f"- {name}: "
            f"{metadata['description']}"
        )
        for (
            name,
            metadata,
        ) in (
            cfg.conversation
            .semantic_actions
            .items()
        )
    )

    prompt = (
        load_prompt(
            "classifier.md"
        )
        + "\n\nDOMAIN:\n"
        + cfg.app.application[
            "domain_description"
        ]
        + "\n\nBUSINESS INTENTS:\n"
        + intent_definitions
        + "\n\nCONVERSATION ACTIONS:\n"
        + action_definitions
        + "\n\nRECENT HISTORY:\n"
        + _format_history(
            history
        )
        + "\n\nCURRENT USER MESSAGE:\n"
        + query
    )

    result = model.invoke(
        prompt
    )

    return QueryClassification(
        **result.model_dump(),
        classifier_source=(
            "llm_fallback"
        ),
    )


def classify_query(
    query: str,
    history: list[dict] | None = None,
) -> QueryClassification:
    history = history or []

    query = query.strip()

    if not query:
        raise ValueError(
            "Query cannot be empty."
        )

    social = _social_intent(
        query
    )

    if social:
        return QueryClassification(
            business_intent="social",
            conversation_action="standalone",
            confidence=1.0,
            requires_context=False,
            requires_retrieval=False,
            resolved_query=query,
            classifier_source=(
                "deterministic"
            ),
        )

    action = _deterministic_action(
        query
    )

    # New conversation + content = standalone.
    if (
        not history
        and action is None
    ):
        action = "standalone"

    # Contextual command without context.
    if (
        not history
        and action
        in {
            "confirm",
            "continue",
            "option_selection",
            "contextual",
        }
    ):
        return QueryClassification(
            business_intent="factual",
            conversation_action="clarify",
            confidence=1.0,
            requires_context=True,
            requires_retrieval=False,
            resolved_query=None,
            classifier_source=(
                "deterministic"
            ),
        )

    threshold = float(
        get_config()
        .conversation
        .local_semantic
        .get(
            "confidence_threshold",
            0.62,
        )
    )

    (
        intent_label,
        intent_score,
    ) = _best_semantic_label(
        query,
        "intent",
    )

    if (
        action is None
        and history
    ):
        (
            action_label,
            action_score,
        ) = _best_semantic_label(
            query,
            "action",
        )

        if (
            action_score
            >= threshold
        ):
            action = action_label

    # High-confidence standalone classification can stay local.
    if (
        action == "standalone"
        and intent_label
        and intent_score
        >= threshold
    ):
        requires_retrieval = (
            intent_label
            not in {
                "social",
                "out_of_scope",
            }
        )

        return QueryClassification(
            business_intent=(
                intent_label
            ),
            conversation_action=(
                "standalone"
            ),
            confidence=float(
                intent_score
            ),
            requires_context=False,
            requires_retrieval=(
                requires_retrieval
            ),
            resolved_query=query,
            classifier_source=(
                "local_semantic"
            ),
        )

    # Rejection is safe to finalize locally.
    if action == "reject":
        return QueryClassification(
            business_intent=(
                intent_label
                or "factual"
            ),
            conversation_action=(
                "reject"
            ),
            confidence=max(
                0.9,
                float(
                    intent_score
                ),
            ),
            requires_context=bool(
                history
            ),
            requires_retrieval=False,
            resolved_query=None,
            classifier_source=(
                "deterministic"
            ),
        )

    # Contextual actions still need exact resolution.
    return _llm_fallback(
        query,
        history,
    )
