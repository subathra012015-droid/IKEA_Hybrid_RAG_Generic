from __future__ import annotations

"""
Query classification module.

This file decides what the user is trying to do before retrieval begins.

Classification order:

    1. Deterministic rules
    2. Local Hugging Face semantic classification
    3. OpenAI fallback

Why this order?

    Deterministic rules
        -> fastest
        -> no model cost

    Hugging Face
        -> local model
        -> semantic understanding
        -> no OpenAI API classification cost

    OpenAI fallback
        -> used only for ambiguity or contextual reasoning

The local Hugging Face model uses cosine similarity.

Important:
    Cosine similarity is NOT a probability.

Example:

    order_tracking = 0.82

does NOT mean:

    "82% probability"

It means that the user-query embedding and the intent-description
embedding have a cosine similarity of 0.82.
"""

import re
from functools import lru_cache

import numpy as np

from langchain_openai import ChatOpenAI

from pydantic import (
    BaseModel,
    Field,
)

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

# ============================================================
# OPENAI STRUCTURED-OUTPUT SCHEMA
# ============================================================


class LLMClassification(BaseModel):
    """
    Structure expected from the OpenAI fallback classifier.

    Using structured output helps prevent the LLM from returning
    arbitrary prose when the application needs predictable fields.
    """

    business_intent: str

    conversation_action: str

    confidence: float = Field(
        ge=0,
        le=1,
    )

    requires_context: bool

    requires_retrieval: bool

    resolved_query: str | None = None


# ============================================================
# TEXT NORMALIZATION
# ============================================================


def _normalize(
    text: str,
) -> str:
    """
    Normalize short conversational messages.

    Example:

        " YES!! "
            ->
        "yes"

    This improves deterministic matching.
    """

    return (
        re.sub(
            r"\s+",
            " ",
            text.strip(),
        )
        .lower()
        .rstrip(" .!?;")
    )


# ============================================================
# LOCAL HUGGING FACE MODEL
# ============================================================


@lru_cache(maxsize=1)
def _local_model():
    """
    Load the local SentenceTransformer model once.

    lru_cache(maxsize=1) means:
        the model is loaded once per Python process
        instead of being reloaded for every user query.

    This saves startup time on subsequent classifications.
    """

    cfg = get_config().conversation.local_semantic

    if not cfg.get(
        "enabled",
        True,
    ):
        return None

    try:
        from sentence_transformers import (
            SentenceTransformer,
        )

        return SentenceTransformer(cfg["model_name"])

    except Exception:
        # If the local model cannot load,
        # the application can still continue
        # using the OpenAI fallback.
        return None


# ============================================================
# SEMANTIC PROTOTYPE EMBEDDINGS
# ============================================================


@lru_cache(maxsize=2)
def _prototype_vectors(
    kind: str,
):
    """
    Build semantic prototype vectors.

    kind="intent":
        Uses business-intent descriptions from config/intents.yaml.

    kind="action":
        Uses semantic-action descriptions from
        config/conversation.yaml.

    These vectors are cached because the descriptions normally
    do not change while the application is running.
    """

    model = _local_model()

    if model is None:
        return {}

    cfg = get_config()

    if kind == "intent":

        definitions = {
            key: value["description"]
            for (
                key,
                value,
            ) in (cfg.intents.business_intents.items())
        }

    else:

        definitions = {
            key: value["description"]
            for (
                key,
                value,
            ) in (cfg.conversation.semantic_actions.items())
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


# ============================================================
# LOCAL SEMANTIC SCORING
# ============================================================


def _best_semantic_label(
    text: str,
    kind: str,
) -> tuple[
    str | None,
    float,
    float,
    float,
]:
    """
    Find the best semantic label.

    Returns:

        best_label
        best_score
        second_best_score
        margin

    Example:

        installation = 0.82
        delivery     = 0.61

        best_score = 0.82
        second_best_score = 0.61
        margin = 0.21

    Why use the margin?

    A high top score alone can be misleading.

    Example:

        installation = 0.82
        delivery     = 0.81

    The first score is high, but the model has almost no clear winner.

    margin:

        0.82 - 0.81 = 0.01

    That query should normally fall back to OpenAI.
    """

    model = _local_model()

    vectors = _prototype_vectors(kind)

    if model is None or not vectors:
        return (
            None,
            0.0,
            0.0,
            0.0,
        )

    # Convert the user's text into an embedding.
    query_vector = model.encode(
        text,
        convert_to_numpy=True,
    )

    # Calculate the vector magnitude.
    query_norm = np.linalg.norm(query_vector) or 1.0

    scored_labels: list[tuple[str, float]] = []

    # Compare the query embedding with every
    # configured semantic prototype.
    for (
        label,
        vector,
    ) in vectors.items():

        vector_norm = np.linalg.norm(vector) or 1.0

        denominator = query_norm * vector_norm

        # Cosine similarity:
        #
        #     A . B
        # ----------------
        # ||A|| * ||B||
        #
        score = float(
            np.dot(
                query_vector,
                vector,
            )
            / denominator
        )

        scored_labels.append(
            (
                label,
                score,
            )
        )

    # Highest semantic similarity first.
    scored_labels.sort(
        key=lambda item: item[1],
        reverse=True,
    )

    best_label = scored_labels[0][0] if scored_labels else None

    best_score = scored_labels[0][1] if scored_labels else 0.0

    second_best_score = scored_labels[1][1] if len(scored_labels) > 1 else 0.0

    margin = best_score - second_best_score

    return (
        best_label,
        best_score,
        second_best_score,
        margin,
    )


# ============================================================
# DETERMINISTIC CONVERSATION ACTIONS
# ============================================================


def _deterministic_action(
    query: str,
) -> str | None:
    """
    Detect very obvious conversational actions without using a model.

    Examples:

        "yes"       -> confirm
        "continue"  -> continue
        "no"        -> reject
        "first"     -> option_selection
        "how much"  -> contextual
    """

    cfg = get_config().conversation

    normalized = _normalize(query)

    # --------------------------------------------------------
    # Exact deterministic words.
    # --------------------------------------------------------
    for label in (
        "confirm",
        "continue",
        "reject",
    ):

        configured = {
            value.lower()
            for value in (
                cfg.deterministic.get(
                    label,
                    [],
                )
            )
        }

        if normalized in configured:
            return label

    # --------------------------------------------------------
    # References to previously displayed options.
    # --------------------------------------------------------
    for pattern in cfg.reference_patterns:

        if re.search(
            pattern,
            normalized,
        ):
            return "option_selection"

    # --------------------------------------------------------
    # Follow-up phrases requiring conversation history.
    # --------------------------------------------------------
    for pattern in cfg.contextual_patterns:

        if re.search(
            pattern,
            normalized,
        ):
            return "contextual"

    return None


# ============================================================
# SOCIAL INTENT
# ============================================================


def _social_intent(
    query: str,
) -> str | None:
    """
    Detect greetings and thanks deterministically.

    Social messages should not trigger:
        embeddings
        Chroma
        BM25
        reranking
        knowledge retrieval
    """

    normalized = _normalize(query)

    phrases = get_config().intents.social_phrases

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

    if normalized in greetings or normalized in thanks:
        return "social"

    return None


# ============================================================
# CONVERSATION-HISTORY FORMATTING
# ============================================================


def _format_history(
    history: list[dict],
) -> str:
    """
    Convert recent conversation history into text for the
    OpenAI fallback classifier.

    Only the configured number of recent messages is included,
    reducing unnecessary prompt tokens.
    """

    limit = int(get_config().app.runtime["history_messages_for_resolution"])

    recent = history[-limit:]

    return "\n".join(
        (f"{item.get('role', '').upper()}: " f"{item.get('content', '')}")
        for item in recent
        if item.get("content")
    )


# ============================================================
# OPENAI FALLBACK CLASSIFIER
# ============================================================


def _llm_fallback(
    query: str,
    history: list[dict],
) -> QueryClassification:
    """
    Use OpenAI only when deterministic/local classification is
    not sufficiently reliable.

    This is the expensive classification path, so we intentionally
    place it last.
    """

    cfg = get_config()

    # --------------------------------------------------------
    # Graceful fallback if an OpenAI key is unavailable.
    # --------------------------------------------------------
    if not settings.openai_api_key:

        return QueryClassification(
            business_intent=("factual"),
            conversation_action=("standalone"),
            confidence=0.4,
            requires_context=False,
            requires_retrieval=True,
            resolved_query=query,
            classifier_source=("fallback_without_api"),
        )

    # --------------------------------------------------------
    # Structured OpenAI classifier.
    # --------------------------------------------------------
    model = ChatOpenAI(
        model=(settings.openai_chat_model),
        api_key=(settings.openai_api_key),
        temperature=0,
    ).with_structured_output(LLMClassification)

    intent_definitions = "\n".join(
        (f"- {name}: " f"{metadata['description']}")
        for (
            name,
            metadata,
        ) in (cfg.intents.business_intents.items())
    )

    action_definitions = "\n".join(
        (f"- {name}: " f"{metadata['description']}")
        for (
            name,
            metadata,
        ) in (cfg.conversation.semantic_actions.items())
    )

    prompt = (
        load_prompt("classifier.md")
        + "\n\nDOMAIN:\n"
        + cfg.app.application["domain_description"]
        + "\n\nBUSINESS INTENTS:\n"
        + intent_definitions
        + "\n\nCONVERSATION ACTIONS:\n"
        + action_definitions
        + "\n\nRECENT HISTORY:\n"
        + _format_history(history)
        + "\n\nCURRENT USER MESSAGE:\n"
        + query
    )

    result = model.invoke(prompt)

    return QueryClassification(
        **result.model_dump(),
        classifier_source=("llm_fallback"),
    )


# ============================================================
# MAIN CLASSIFICATION FUNCTION
# ============================================================


def classify_query(
    query: str,
    history: list[dict] | None = None,
) -> QueryClassification:
    """
    Classify one user query.

    Decision path:

        User query
            |
            v
        Social/deterministic rules
            |
            v
        Local Hugging Face semantic classifier
            |
            |-- strong similarity + clear margin
            |       -> accept locally
            |
            |-- uncertain / contextual
                    -> OpenAI fallback
    """

    history = history or []

    query = query.strip()

    if not query:

        raise ValueError("Query cannot be empty.")

    # ========================================================
    # STEP 1 - SOCIAL MESSAGE
    # ========================================================

    social = _social_intent(query)

    if social:

        return QueryClassification(
            business_intent=("social"),
            conversation_action=("standalone"),
            confidence=1.0,
            requires_context=False,
            requires_retrieval=False,
            resolved_query=query,
            classifier_source=("deterministic"),
        )

    # ========================================================
    # STEP 2 - DETERMINISTIC CONVERSATION ACTION
    # ========================================================

    action = _deterministic_action(query)

    # A meaningful first message with no previous conversation
    # should be treated as a standalone query.
    #
    # Example:
    #
    #     "kitchen installation"
    #
    # should NOT be treated as a contextual follow-up simply
    # because it is short.
    if not history and action is None:
        action = "standalone"

    # --------------------------------------------------------
    # Context command without actual context.
    #
    # Example:
    #
    #     First user message = "yes"
    #
    # We cannot know what the user is confirming.
    # --------------------------------------------------------
    if not history and action in {
        "confirm",
        "continue",
        "option_selection",
        "contextual",
    }:

        return QueryClassification(
            business_intent=("factual"),
            conversation_action=("clarify"),
            confidence=1.0,
            requires_context=True,
            requires_retrieval=False,
            resolved_query=None,
            classifier_source=("deterministic"),
        )

    # ========================================================
    # STEP 3 - LOCAL HF THRESHOLDS
    # ========================================================

    local_semantic_cfg = get_config().conversation.local_semantic

    minimum_similarity = float(
        local_semantic_cfg.get(
            "minimum_similarity",
            0.62,
        )
    )

    minimum_margin = float(
        local_semantic_cfg.get(
            "minimum_margin",
            0.05,
        )
    )

    # ========================================================
    # STEP 4 - LOCAL BUSINESS-INTENT CLASSIFICATION
    # ========================================================

    (
        intent_label,
        intent_score,
        intent_second_score,
        intent_margin,
    ) = _best_semantic_label(
        query,
        "intent",
    )

    # ========================================================
    # STEP 5 - LOCAL CONVERSATION-ACTION CLASSIFICATION
    #
    # We only need semantic action classification when there
    # is conversation history and no deterministic action
    # already matched.
    # ========================================================

    if action is None and history:

        (
            action_label,
            action_score,
            action_second_score,
            action_margin,
        ) = _best_semantic_label(
            query,
            "action",
        )

        # Accept the HF action only when:
        #
        #   1. top similarity is strong enough
        #   2. top result clearly beats second place
        if action_score >= minimum_similarity and action_margin >= minimum_margin:

            action = action_label

    # ========================================================
    # STEP 6 - STRONG STANDALONE QUERY
    #
    # If HF has both:
    #
    #   strong similarity
    #   clear margin
    #
    # we skip the OpenAI classifier.
    # ========================================================

    if (
        action == "standalone"
        and intent_label
        and intent_score >= minimum_similarity
        and intent_margin >= minimum_margin
    ):

        requires_retrieval = intent_label not in {
            "social",
            "out_of_scope",
        }

        return QueryClassification(
            business_intent=(intent_label),
            conversation_action=("standalone"),
            # This value remains the raw cosine-similarity score.
            # It should not be interpreted as a probability.
            confidence=float(intent_score),
            requires_context=False,
            requires_retrieval=(requires_retrieval),
            resolved_query=query,
            classifier_source=("local_semantic"),
        )

    # ========================================================
    # STEP 7 - REJECTION
    #
    # "no", "stop", etc. are safe to finish locally.
    # ========================================================

    if action == "reject":

        return QueryClassification(
            business_intent=(intent_label or "factual"),
            conversation_action=("reject"),
            confidence=max(
                0.9,
                float(intent_score),
            ),
            requires_context=bool(history),
            requires_retrieval=False,
            resolved_query=None,
            classifier_source=("deterministic"),
        )

    # ========================================================
    # STEP 8 - OPENAI FALLBACK
    #
    # Reached when:
    #
    #   - local similarity is weak
    #   - top results are too close
    #   - contextual meaning requires deeper reasoning
    #
    # This is deliberately last to reduce API calls.
    # ========================================================

    return _llm_fallback(
        query,
        history,
    )
