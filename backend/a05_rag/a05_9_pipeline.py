from __future__ import annotations

from dataclasses import dataclass

from backend.a01_config.a01_3_config_loader import (
    get_config,
)
from backend.a04_retrieval.a04_7_pipeline import (
    HybridRetrievalPipeline,
)
from backend.a05_rag.a05_4_intent_retriever import (
    IntentRetrievalResult,
    retrieve_for_intent,
)
from backend.a05_rag.a05_6_generator import (
    GeneratedAnswer,
    generate_grounded_answer,
)
from backend.a05_rag.a05_7_conversation_manager import (
    ConversationState,
    build_assistant_history_text,
)


@dataclass
class RAGPipelineResult:
    query: str
    retrieval_result: (
        IntentRetrievalResult
    )
    generated_answer: (
        GeneratedAnswer
    )


class ConversationalAssistant:
    def __init__(
        self,
        retrieval_pipeline: HybridRetrievalPipeline,
    ) -> None:
        if not retrieval_pipeline.is_ready:
            raise RuntimeError(
                "Retrieval pipeline "
                "must be initialized first."
            )

        self.retrieval_pipeline = (
            retrieval_pipeline
        )

        history_size = int(
            get_config()
            .app
            .runtime[
                "conversation_history_messages"
            ]
        )

        self.conversation = (
            ConversationState(
                max_messages=(
                    history_size
                )
            )
        )

    def invoke(
        self,
        query: str,
    ) -> RAGPipelineResult:
        query = query.strip()

        if not query:
            raise ValueError(
                "Query cannot be empty."
            )

        history = (
            self.conversation
            .as_dict_list()
        )

        retrieval_result = (
            retrieve_for_intent(
                query=query,
                retrieval_pipeline=(
                    self.retrieval_pipeline
                ),
                conversation_history=(
                    history
                ),
            )
        )

        generated = (
            generate_grounded_answer(
                retrieval_result
            )
        )

        self.conversation.add(
            "user",
            query,
        )

        self.conversation.add(
            "assistant",
            build_assistant_history_text(
                generated.answer,
                generated.options,
                generated.follow_up_question,
            ),
        )

        return RAGPipelineResult(
            query=query,
            retrieval_result=(
                retrieval_result
            ),
            generated_answer=(
                generated
            ),
        )

    def clear_conversation(
        self,
    ) -> None:
        self.conversation.clear()


def print_customer_response(
    result: RAGPipelineResult,
) -> None:
    answer = (
        result.generated_answer
    )

    cfg = get_config().generation

    print()
    print(
        answer.answer
    )

    if answer.options:
        print()

        for index, option in enumerate(
            answer.options,
            start=1,
        ):
            print(
                f"{index}. {option}"
            )

    if answer.follow_up_question:
        print()
        print(
            answer.follow_up_question
        )

    if (
        cfg.source_display
        .get(
            "enabled",
            True,
        )
        and answer.sources
    ):
        print()
        print(
            f"{cfg.source_display.get('label', 'Source')}:"
        )

        for source in answer.sources:
            print(source)


def run_terminal_chat(
    assistant: ConversationalAssistant,
) -> None:
    cfg = get_config()

    terminal = (
        cfg.app.ui[
            "terminal"
        ]
    )

    exit_commands = {
        value.lower()
        for value in (
            terminal.get(
                "exit_commands",
                ["exit"],
            )
        )
    }

    clear_commands = {
        value.lower()
        for value in (
            terminal.get(
                "clear_commands",
                ["clear"],
            )
        )
    }

    print()
    print("=" * 70)
    print(
        f"{cfg.app.application['domain_name']} "
        "CUSTOMER ASSISTANT"
    )
    print("=" * 70)

    while True:
        print()

        query = input(
            "You: "
        ).strip()

        if not query:
            continue

        command = query.lower()

        if command in exit_commands:
            print()
            print(
                "Assistant: Goodbye."
            )
            break

        if command in clear_commands:
            assistant.clear_conversation()

            print()
            print(
                "Assistant: "
                "Conversation cleared."
            )

            continue

        try:
            result = assistant.invoke(
                query
            )

            print()
            print(
                "Assistant:",
                end="",
            )

            print_customer_response(
                result
            )

        except Exception as error:
            print()
            print(
                "Assistant: An error occurred "
                "while processing the request."
            )
            print(
                f"Development error: {error}"
            )
