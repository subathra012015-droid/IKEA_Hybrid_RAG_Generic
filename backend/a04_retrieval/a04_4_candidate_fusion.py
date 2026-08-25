from __future__ import annotations

from dataclasses import dataclass
from langchain_core.documents import Document

from backend.a04_retrieval.a04_3_bm25_index import (
    BM25SearchResult,
)


@dataclass
class FusedSearchResult:
    document: Document
    document_id: str
    fusion_score: float
    semantic_rank: int | None
    semantic_score: float | None
    bm25_rank: int | None
    bm25_score: float | None
    sources: list[str]
    final_rank: int


def build_document_id(
    document: Document,
) -> str:
    if document.metadata.get("document_type") == "child":
        return (
            f"{document.metadata.get('parent_faq_id')}"
            f"_chunk_{document.metadata.get('chunk_index', 0)}"
        )

    return (
        f"{document.metadata.get('faq_id')}_parent"
    )


def fuse_results(
    semantic_results: list[tuple[Document, float]],
    bm25_results: list[BM25SearchResult],
    rrf_k: int,
    top_k: int,
) -> list[FusedSearchResult]:
    combined = {}

    for rank, (
        document,
        score,
    ) in enumerate(
        semantic_results,
        start=1,
    ):
        doc_id = build_document_id(document)

        combined[doc_id] = {
            "document": document,
            "document_id": doc_id,
            "fusion_score": (
                1.0
                / (
                    rrf_k
                    + rank
                )
            ),
            "semantic_rank": rank,
            "semantic_score": float(score),
            "bm25_rank": None,
            "bm25_score": None,
            "sources": ["semantic"],
        }

    for item in bm25_results:
        doc_id = build_document_id(
            item.document
        )

        contribution = (
            1.0
            / (
                rrf_k
                + item.rank
            )
        )

        if doc_id in combined:
            combined[doc_id][
                "fusion_score"
            ] += contribution

            combined[doc_id][
                "bm25_rank"
            ] = item.rank

            combined[doc_id][
                "bm25_score"
            ] = item.score

            if "bm25" not in combined[doc_id]["sources"]:
                combined[doc_id]["sources"].append(
                    "bm25"
                )
        else:
            combined[doc_id] = {
                "document": item.document,
                "document_id": doc_id,
                "fusion_score": contribution,
                "semantic_rank": None,
                "semantic_score": None,
                "bm25_rank": item.rank,
                "bm25_score": item.score,
                "sources": ["bm25"],
            }

    ranked = sorted(
        combined.values(),
        key=lambda item: item[
            "fusion_score"
        ],
        reverse=True,
    )[:top_k]

    return [
        FusedSearchResult(
            **item,
            final_rank=rank,
        )
        for rank, item in enumerate(
            ranked,
            start=1,
        )
    ]
