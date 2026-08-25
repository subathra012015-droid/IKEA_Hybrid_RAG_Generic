from __future__ import annotations

from dataclasses import dataclass
from langchain_core.documents import Document


@dataclass
class GroundedContext:
    context_text: str
    documents: list[Document]
    source_urls: list[str]


def build_grounded_context(
    documents: list[Document],
) -> GroundedContext:
    unique = []
    seen = set()
    sources = []

    for document in documents:
        normalized = (
            " ".join(
                document.page_content
                .split()
            )
            .lower()
        )

        if (
            not normalized
            or normalized in seen
        ):
            continue

        seen.add(
            normalized
        )

        unique.append(
            document
        )

        source = str(
            document.metadata.get(
                "source",
                "",
            )
        ).strip()

        if (
            source
            and source
            not in sources
        ):
            sources.append(
                source
            )

    blocks = []

    for index, document in enumerate(
        unique,
        start=1,
    ):
        blocks.append(
            (
                f"[DOCUMENT {index}]\n"
                f"Category: "
                f"{document.metadata.get('category', '')}\n"
                f"Question: "
                f"{document.metadata.get('question', '')}\n"
                f"Source: "
                f"{document.metadata.get('source', '')}\n\n"
                f"{document.page_content}"
            )
        )

    return GroundedContext(
        context_text=(
            "\n\n".join(
                blocks
            )
        ),
        documents=unique,
        source_urls=sources,
    )
