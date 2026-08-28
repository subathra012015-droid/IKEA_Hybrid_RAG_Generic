from __future__ import annotations

"""
Hybrid retrieval module.

Retrieval architecture:

                         USER QUERY
                              |
                              v
                    One query embedding
                              |
              +---------------+---------------+
              |                               |
              v                               v
        Vector retrieval                  BM25 retrieval
        parent + child                    parent + child
              |                               |
              +---------------+---------------+
                              |
                              v
                             RRF
                              |
                              v
                  Conditional reranking
                              |
                              v
                      Best parent FAQ
                              |
                              v
                       Related children


Important optimizations:

1. Query embedding is generated once.
2. Parent/child semantic search reuses the same vector.
3. Semantic and lexical retrieval run in parallel.
4. OpenAI reranker is called only when RRF looks ambiguous.
"""

from concurrent.futures import (
    ThreadPoolExecutor,
)

from dataclasses import (
    dataclass,
)

from functools import (
    lru_cache,
)

import os

from langchain_core.documents import (
    Document,
)

from backend.a01_config.a01_3_config_loader import (
    get_config,
)

from backend.a04_retrieval.a04_1_embeddings import (
    get_embedding_model,
)

from backend.a04_retrieval.a04_2_chroma_store import (
    get_children_for_parent,
    query_by_vector,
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

# ============================================================
# RESULT OBJECT
# ============================================================


@dataclass
class HybridRetrievalResult:
    """
    Contains all important retrieval outputs.

    parent_candidates:
        RRF-fused parent FAQ results.

    parent_reranked:
        Parent results after conditional reranking.
        If reranking was skipped, this simply contains the top
        RRF results.

    child_candidates:
        RRF-fused child chunks.

    best_parent:
        The parent FAQ selected as the strongest match.

    related_children:
        Child chunks belonging to that parent.
    """

    query: str

    parent_candidates: list[FusedSearchResult]

    parent_reranked: list[FusedSearchResult]

    child_candidates: list[FusedSearchResult]

    best_parent: Document | None

    related_children: list[Document]


# ============================================================
# PARALLEL WORKER CONFIGURATION
# ============================================================


def _max_workers() -> int:
    """
    Determine the number of worker threads used by retrieval.

    In auto mode:
        use the available CPU count
        but remain inside the configured maximum.

    The retrieval tasks are primarily waiting on:
        Chroma
        embedding/vector operations
        BM25

    so a small thread pool can reduce total query latency.
    """

    cfg = get_config().performance.retrieval["max_workers"]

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
                os.cpu_count() or fallback,
            ),
        )

    return fallback


# ============================================================
# QUERY EMBEDDING CACHE
# ============================================================


@lru_cache(maxsize=256)
def _embed_query_cached(
    query: str,
) -> tuple[float, ...]:
    """
    Embed a query once and cache the resulting vector.

    Example:

        query = "kitchen installation"

    Instead of:

        embed for parent search
        embed again for child search

    we do:

        embed once
             |
        same vector
          /      \\
       parent    child

    This avoids duplicate embedding API calls.
    """

    vector = get_embedding_model().embed_query(query)

    return tuple(float(value) for value in vector)


# ============================================================
# CONDITIONAL RERANK DECISION
# ============================================================


def _should_rerank(
    candidates: list[FusedSearchResult],
) -> bool:
    """
    Decide whether the expensive LLM reranker is needed.

    Cases:

    1. Reranking globally disabled
         -> False

    2. Conditional reranking disabled
         -> True
         Preserve previous behavior.

    3. Too few candidates
         -> False
         No meaningful ambiguity to resolve.

    4. Top two RRF scores are close
         -> True

    5. Top result came from only one retrieval source
         -> True, if configured.

    6. Clear winner supported by semantic + BM25
         -> False

    Why relative margin?

    Example RRF scores:

        first  = 0.0325
        second = 0.0318

    Absolute difference:

        0.0007

    This number alone is difficult to interpret.

    Relative difference:

        (0.0325 - 0.0318) / 0.0325

        approximately 2.15%

    That tells us the top two results are very close.
    """

    rerank_cfg = get_config().retrieval.reranking

    # --------------------------------------------------------
    # Global reranking switch.
    # --------------------------------------------------------
    if not rerank_cfg.get(
        "enabled",
        True,
    ):
        return False

    conditional_cfg = rerank_cfg.get(
        "conditional",
        {},
    )

    # --------------------------------------------------------
    # If conditional mode is disabled, preserve the original
    # behavior: rerank every retrieval.
    # --------------------------------------------------------
    if not conditional_cfg.get(
        "enabled",
        True,
    ):
        return True

    minimum_candidates = int(
        conditional_cfg.get(
            "minimum_candidates",
            2,
        )
    )

    # Nothing meaningful to compare.
    if len(candidates) < minimum_candidates:
        return False

    top = candidates[0]

    second = candidates[1]

    top_score = float(top.fusion_score)

    second_score = float(second.fusion_score)

    # Defensive fallback:
    # an invalid/zero top score should not be trusted.
    if top_score <= 0:
        return True

    relative_margin = (top_score - second_score) / top_score

    maximum_relative_margin = float(
        conditional_cfg.get(
            "maximum_relative_margin",
            0.15,
        )
    )

    # --------------------------------------------------------
    # Close top results = ambiguous = rerank.
    # --------------------------------------------------------
    if relative_margin <= maximum_relative_margin:
        return True

    rerank_single_source = bool(
        conditional_cfg.get(
            "rerank_single_source_top_result",
            True,
        )
    )

    # --------------------------------------------------------
    # RRF candidate support.
    #
    # sources can contain:
    #
    #     ["semantic"]
    #     ["bm25"]
    #     ["semantic", "bm25"]
    #
    # A result supported by both retrieval methods generally
    # has stronger hybrid evidence.
    # --------------------------------------------------------
    if rerank_single_source and len(top.sources) < 2:
        return True

    # Strong, well-separated hybrid winner.
    return False


# ============================================================
# MAIN HYBRID RETRIEVAL
# ============================================================


def hybrid_retrieve(
    query: str,
    parent_bm25: BM25Index,
    child_bm25: BM25Index,
) -> HybridRetrievalResult:
    """
    Execute the full hybrid-retrieval flow.
    """

    cfg = get_config()

    retrieval_cfg = cfg.retrieval

    semantic_top_k = int(retrieval_cfg.semantic["top_k"])

    bm25_top_k = int(retrieval_cfg.bm25["top_k"])

    fusion_top_k = int(retrieval_cfg.fusion["top_k"])

    rrf_k = int(retrieval_cfg.fusion["rrf_k"])

    rerank_top_k = int(retrieval_cfg.reranking["top_k"])

    # ========================================================
    # STEP 1 - ONE QUERY EMBEDDING
    # ========================================================

    vector = list(_embed_query_cached(query))

    # ========================================================
    # STEP 2 - DEFINE RETRIEVAL BRANCHES
    # ========================================================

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

    # ========================================================
    # STEP 3 - RUN RETRIEVAL IN PARALLEL
    # ========================================================

    parallel = bool(
        cfg.performance.retrieval["parallel"].get(
            "enabled",
            True,
        )
    )

    if parallel:

        with ThreadPoolExecutor(max_workers=(_max_workers())) as pool:

            future_parent_semantic = pool.submit(parent_semantic)

            future_child_semantic = pool.submit(child_semantic)

            future_parent_bm25 = pool.submit(parent_lexical)

            future_child_bm25 = pool.submit(child_lexical)

            parent_sem = future_parent_semantic.result()

            child_sem = future_child_semantic.result()

            parent_bm = future_parent_bm25.result()

            child_bm = future_child_bm25.result()

    else:

        parent_sem = parent_semantic()

        child_sem = child_semantic()

        parent_bm = parent_lexical()

        child_bm = child_lexical()

    # ========================================================
    # STEP 4 - RECIPROCAL RANK FUSION
    # ========================================================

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

    # ========================================================
    # STEP 5 - CONDITIONAL RERANKING
    # ========================================================

    reranking_required = _should_rerank(parent_fused)

    if reranking_required:

        # Expensive branch:
        # calls the configured OpenAI reranking model.
        parent_reranked = rerank_candidates(
            query,
            parent_fused,
            rerank_top_k,
        )

    else:

        # Cheap branch:
        # trust the RRF order directly.
        parent_reranked = parent_fused[:rerank_top_k]

    # ========================================================
    # STEP 6 - BEST PARENT
    # ========================================================

    best_parent = parent_reranked[0].document if parent_reranked else None

    # ========================================================
    # STEP 7 - RETRIEVE RELATED CHILDREN
    # ========================================================

    related_children: list[Document] = []

    if best_parent is not None:

        parent_id = str(
            best_parent.metadata.get("parent_faq_id")
            or best_parent.metadata.get("faq_id")
            or ""
        )

        if parent_id:

            related_children = get_children_for_parent(parent_id)

    # ========================================================
    # STEP 8 - RETURN COMPLETE RETRIEVAL RESULT
    # ========================================================

    return HybridRetrievalResult(
        query=query,
        parent_candidates=(parent_fused),
        parent_reranked=(parent_reranked),
        child_candidates=(child_fused),
        best_parent=(best_parent),
        related_children=(related_children),
    )
