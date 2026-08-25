from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import lru_cache
import os

from langchain_core.documents import Document

from backend.a01_config.a01_3_config_loader import (
    get_config,
)
from backend.a04_retrieval.a04_1_embeddings import (
    get_embedding_model,
)
from backend.a04_retrieval.a04_2_chroma_store import (
    query_by_vector,
    get_children_for_parent,
)
from backend.a04_retrieval.a04_3_bm25_index import (
    BM25Index,
)
from backend.a04_retrieval.a04_4_candidate_fusion import (
    FusedSearchResult,
    fuse_results,
)
from backend.a04_retrieval.a04_5_reranker import (
    rerank_candidates,
)


@dataclass
class HybridRetrievalResult:
    query: str
    parent_candidates: list[FusedSearchResult]
    parent_reranked: list[FusedSearchResult]
    child_candidates: list[FusedSearchResult]
    best_parent: Document | None
    related_children: list[Document]


def _max_workers() -> int:
    cfg = get_config().performance.retrieval[
        "max_workers"
    ]

    fallback = int(
        cfg.get(
            "fallback",
            4,
        )
    )

    maximum = int(
        cfg.get(
            "maximum",
            8,
        )
    )

    if cfg.get("mode") == "auto":
        return max(
            2,
            min(
                maximum,
                os.cpu_count()
                or fallback,
            ),
        )

    return fallback


@lru_cache(maxsize=256)
def _embed_query_cached(
    query: str,
) -> tuple[float, ...]:
    vector = (
        get_embedding_model()
        .embed_query(
            query
        )
    )

    return tuple(
        float(value)
        for value in vector
    )


def hybrid_retrieve(
    query: str,
    parent_bm25: BM25Index,
    child_bm25: BM25Index,
) -> HybridRetrievalResult:
    cfg = get_config()
    retrieval_cfg = cfg.retrieval

    semantic_top_k = int(
        retrieval_cfg.semantic[
            "top_k"
        ]
    )
    bm25_top_k = int(
        retrieval_cfg.bm25[
            "top_k"
        ]
    )
    fusion_top_k = int(
        retrieval_cfg.fusion[
            "top_k"
        ]
    )
    rrf_k = int(
        retrieval_cfg.fusion[
            "rrf_k"
        ]
    )
    rerank_top_k = int(
        retrieval_cfg.reranking[
            "top_k"
        ]
    )

    vector = list(
        _embed_query_cached(
            query
        )
    )

    def parent_semantic():
        return query_by_vector(
            vector,
            "parent",
            semantic_top_k,
        )

    def child_semantic():
        return query_by_vector(
            vector,
            "child",
            semantic_top_k,
        )

    def parent_lexical():
        return parent_bm25.search(
            query,
            bm25_top_k,
        )

    def child_lexical():
        return child_bm25.search(
            query,
            bm25_top_k,
        )

    parallel = bool(
        cfg.performance.retrieval[
            "parallel"
        ].get(
            "enabled",
            True,
        )
    )

    if parallel:
        with ThreadPoolExecutor(
            max_workers=_max_workers()
        ) as pool:
            future_parent_semantic = pool.submit(
                parent_semantic
            )
            future_child_semantic = pool.submit(
                child_semantic
            )
            future_parent_bm25 = pool.submit(
                parent_lexical
            )
            future_child_bm25 = pool.submit(
                child_lexical
            )

            parent_sem = (
                future_parent_semantic
                .result()
            )
            child_sem = (
                future_child_semantic
                .result()
            )
            parent_bm = (
                future_parent_bm25
                .result()
            )
            child_bm = (
                future_child_bm25
                .result()
            )
    else:
        parent_sem = parent_semantic()
        child_sem = child_semantic()
        parent_bm = parent_lexical()
        child_bm = child_lexical()

    parent_fused = fuse_results(
        parent_sem,
        parent_bm,
        rrf_k=rrf_k,
        top_k=fusion_top_k,
    )

    child_fused = fuse_results(
        child_sem,
        child_bm,
        rrf_k=rrf_k,
        top_k=fusion_top_k,
    )

    parent_reranked = (
        rerank_candidates(
            query,
            parent_fused,
            rerank_top_k,
        )
        if retrieval_cfg.reranking.get(
            "enabled",
            True,
        )
        else parent_fused[:rerank_top_k]
    )

    best_parent = (
        parent_reranked[0].document
        if parent_reranked
        else None
    )

    related_children = []

    if best_parent is not None:
        parent_id = str(
            best_parent.metadata.get(
                "parent_faq_id"
            )
            or best_parent.metadata.get(
                "faq_id"
            )
            or ""
        )

        if parent_id:
            related_children = (
                get_children_for_parent(
                    parent_id
                )
            )

    return HybridRetrievalResult(
        query=query,
        parent_candidates=parent_fused,
        parent_reranked=parent_reranked,
        child_candidates=child_fused,
        best_parent=best_parent,
        related_children=related_children,
    )
