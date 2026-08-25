from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class ConversationMessage:
    role: str
    content: str


@dataclass
class ConversationState:
    max_messages: int
    messages: list[
        ConversationMessage
    ] = field(
        default_factory=list
    )

    def add(
        self,
        role: str,
        content: str,
    ) -> None:
        content = content.strip()

        if not content:
            return

        self.messages.append(
            ConversationMessage(
                role=role.strip().lower(),
                content=content,
            )
        )

        if (
            len(self.messages)
            > self.max_messages
        ):
            self.messages = (
                self.messages[
                    -self.max_messages:
                ]
            )

    def as_dict_list(
        self,
    ) -> list[dict]:
        return [
            {
                "role": item.role,
                "content": item.content,
            }
            for item in self.messages
        ]

    def clear(
        self,
    ) -> None:
        self.messages.clear()


def build_assistant_history_text(
    answer: str,
    options: list[str],
    follow_up_question: str,
) -> str:
    parts = (
        [answer.strip()]
        if answer.strip()
        else []
    )

    if options:
        parts.append(
            (
                "Available options:\n"
                + "\n".join(
                    (
                        f"{index}. "
                        f"{option}"
                    )
                    for (
                        index,
                        option,
                    ) in enumerate(
                        options,
                        start=1,
                    )
                )
            )
        )

    if follow_up_question.strip():
        parts.append(
            follow_up_question.strip()
        )

    return "\n\n".join(
        parts
    )
