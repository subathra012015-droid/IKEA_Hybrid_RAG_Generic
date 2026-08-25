from __future__ import annotations

from pydantic import BaseModel
from langchain_openai import ChatOpenAI

from backend.a01_config.a01_1_settings import (
    settings,
)
from backend.a01_config.a01_3_config_loader import (
    get_config,
    load_prompt,
)
from backend.a05_rag.a05_4_intent_retriever import (
    IntentRetrievalResult,
)
from backend.a05_rag.a05_5_context_builder import (
    build_grounded_context,
)


class GeneratedAnswer(BaseModel):
    answer: str
    options: list[str] = []
    follow_up_question: str = ""
    sources: list[str] = []
    grounded: bool = True


class LLMAnswer(BaseModel):
    answer: str
    options: list[str] = []
    follow_up_question: str = ""
    grounded: bool = True


def _social_answer(
    query: str,
) -> GeneratedAnswer:
    phrases = (
        get_config()
        .intents
        .social_phrases
    )

    normalized = query.strip().lower()

    thanks = {
        value.lower()
        for value in (
            phrases.get(
                "thanks",
                [],
            )
        )
    }

    if normalized in thanks:
        text = (
            "You're welcome. "
            "What else would you like to know?"
        )
    else:
        domain = (
            get_config()
            .app
            .application[
                "domain_name"
            ]
        )

        text = (
            f"Hi! How can I help "
            f"with your {domain} question?"
        )

    return GeneratedAnswer(
        answer=text,
        grounded=True,
    )


def generate_grounded_answer(
    retrieval_result: IntentRetrievalResult,
) -> GeneratedAnswer:
    classification = (
        retrieval_result
        .classification
    )

    cfg = get_config()

    if (
        classification
        .business_intent
        == "social"
    ):
        return _social_answer(
            retrieval_result
            .original_query
        )

    if (
        classification
        .conversation_action
        == "reject"
    ):
        return GeneratedAnswer(
            answer=(
                "Okay. What else would "
                "you like to know?"
            ),
            grounded=True,
        )

    if (
        not classification
        .requires_retrieval
    ):
        if (
            classification
            .conversation_action
            == "clarify"
        ):
            return GeneratedAnswer(
                answer=(
                    "What topic would you "
                    "like to continue with?"
                ),
                grounded=True,
            )

        return GeneratedAnswer(
            answer=(
                cfg.generation
                .fallback[
                    "unsupported_answer"
                ]
            ),
            grounded=False,
        )

    context = (
        build_grounded_context(
            retrieval_result
            .selected_documents
        )
    )

    if not context.documents:
        return GeneratedAnswer(
            answer=(
                cfg.generation
                .fallback[
                    "unsupported_answer"
                ]
            ),
            grounded=False,
        )

    model = ChatOpenAI(
        model=settings.openai_chat_model,
        api_key=settings.openai_api_key,
        temperature=float(
            cfg.generation
            .temperature
        ),
    ).with_structured_output(
        LLMAnswer
    )

    prompt = (
        load_prompt(
            "answer_generator.md"
        )
        + "\n\nDOMAIN:\n"
        + cfg.app.application[
            "domain_description"
        ]
        + "\n\nEXTERNAL ACTIONS ENABLED:\n"
        + str(
            bool(
                cfg.generation
                .capability
                .get(
                    "allow_external_actions",
                    False,
                )
            )
        )
        + "\n\nBUSINESS INTENT:\n"
        + classification
        .business_intent
        + "\n\nUSER QUERY:\n"
        + retrieval_result
        .original_query
        + "\n\nRETRIEVAL QUERY:\n"
        + retrieval_result
        .retrieval_query
        + "\n\nFALLBACK RESPONSE:\n"
        + cfg.generation
        .fallback[
            "unsupported_answer"
        ]
        + "\n\nCONTEXT:\n"
        + context.context_text
    )

    result = model.invoke(
        prompt
    )

    options = []
    seen = set()

    for option in result.options:
        cleaned = str(
            option
        ).strip()

        key = cleaned.lower()

        if (
            cleaned
            and key not in seen
        ):
            seen.add(key)
            options.append(
                cleaned
            )

    return GeneratedAnswer(
        answer=result.answer.strip(),
        options=options,
        follow_up_question=(
            result
            .follow_up_question
            .strip()
        ),
        sources=(
            context.source_urls
        ),
        grounded=bool(
            result.grounded
        ),
    )
