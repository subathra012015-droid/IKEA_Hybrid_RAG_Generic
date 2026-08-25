from __future__ import annotations

import re
from dataclasses import dataclass

from langchain_core.documents import Document
from rank_bm25 import BM25Okapi


@dataclass
class BM25SearchResult:
    document: Document
    score: float
    rank: int
    document_type: str


def tokenize_text(text: str) -> list[str]:
    return re.findall(
        r"[a-z0-9]+(?:['-][a-z0-9]+)*",
        text.lower(),
    )


def build_search_text(
    document: Document,
) -> str:
    question = str(
        document.metadata.get("question", "")
    )
    category = str(
        document.metadata.get("category", "")
    )

    return (
        f"Question: {question}\n"
        f"Category: {category}\n"
        f"Content: {document.page_content}"
    )


class BM25Index:
    def __init__(
        self,
        documents: list[Document],
        document_type: str,
    ) -> None:
        if not documents:
            raise ValueError(
                "Cannot build BM25 without documents."
            )

        self.documents = documents
        self.document_type = document_type

        corpus = [
            tokenize_text(
                build_search_text(doc)
            )
            for doc in documents
        ]

        self.index = BM25Okapi(corpus)

    def search(
        self,
        query: str,
        top_k: int,
    ) -> list[BM25SearchResult]:
        tokens = tokenize_text(query)

        if not tokens:
            return []

        scores = self.index.get_scores(tokens)

        ranked = sorted(
            range(len(scores)),
            key=lambda index: scores[index],
            reverse=True,
        )

        results = []

        for index in ranked:
            score = float(scores[index])

            if score <= 0:
                continue

            results.append(
                BM25SearchResult(
                    document=self.documents[index],
                    score=score,
                    rank=len(results) + 1,
                    document_type=self.document_type,
                )
            )

            if len(results) >= top_k:
                break

        return results
