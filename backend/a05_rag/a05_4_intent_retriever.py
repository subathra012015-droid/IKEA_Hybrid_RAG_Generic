from __future__ import annotations

from dataclasses import dataclass
from langchain_core.documents import Document

from backend.a01_config.a01_3_config_loader import (
    get_config,
)
from backend.a04_retrieval.a04_7_pipeline import (
    HybridRetrievalPipeline,
)
from backend.a05_rag.a05_1_classification_schema import (
    QueryClassification,
)
from backend.a05_rag.a05_2_classifier import (
    classify_query,
)
from backend.a05_rag.a05_3_query_router import (
    QueryRoute,
    route_query,
)


@dataclass
class IntentRetrievalResult:
    original_query: str
    retrieval_query: str
    classification: QueryClassification
    route: QueryRoute
    selected_documents: list[Document]
    best_parent: Document | None
    related_children: list[Document]


def _dedupe(
    documents: list[Document],
) -> list[Document]:
    seen = set()
    result = []

    for document in documents:
        key = (
            str(
                document.metadata.get(
                    "parent_faq_id",
                    "",
                )
            ),
            str(
                document.metadata.get(
                    "document_type",
                    "",
                )
            ),
            int(
                document.metadata.get(
                    "chunk_index",
                    0,
                )
            ),
            document.page_content,
        )

        if key in seen:
            continue

        seen.add(key)
        result.append(document)

    return result


def _focused(
    hybrid,
) -> list[Document]:
    cfg = (
        get_config()
        .retrieval
        .focused_retrieval
    )

    child_top_k = int(
        cfg.get(
            "child_top_k",
            3,
        )
    )

    parent_top_k = int(
        cfg.get(
            "parent_top_k",
            1,
        )
    )

    documents = [
        item.document
        for item in (
            hybrid.child_candidates[
                :child_top_k
            ]
        )
    ]

    documents.extend(
        item.document
        for item in (
            hybrid.parent_reranked[
                :parent_top_k
            ]
        )
    )

    return _dedupe(
        documents
    )


def _multi_target(
    hybrid,
) -> list[Document]:
    cfg = (
        get_config()
        .retrieval
        .comparison_retrieval
    )

    child_top_k = int(
        cfg.get(
            "child_top_k",
            8,
        )
    )

    parent_top_k = int(
        cfg.get(
            "parent_top_k",
            4,
        )
    )

    documents = [
        item.document
        for item in (
            hybrid.child_candidates[
                :child_top_k
            ]
        )
    ]

    documents.extend(
        item.document
        for item in (
            hybrid.parent_reranked[
                :parent_top_k
            ]
        )
    )

    return _dedupe(
        documents
    )


def retrieve_for_intent(
    query: str,
    retrieval_pipeline: HybridRetrievalPipeline,
    conversation_history: list[dict] | None = None,
) -> IntentRetrievalResult:
    history = (
        conversation_history
        or []
    )

    classification = classify_query(
        query,
        history,
    )

    route = route_query(
        classification
    )

    retrieval_query = (
        classification
        .resolved_query
        or query
    )

    if not route.use_retrieval:
        return IntentRetrievalResult(
            original_query=query,
            retrieval_query=(
                retrieval_query
            ),
            classification=(
                classification
            ),
            route=route,
            selected_documents=[],
            best_parent=None,
            related_children=[],
        )

    hybrid = (
        retrieval_pipeline.retrieve(
            retrieval_query
        )
    )

    if route.expand_parent:
        documents = []

        if hybrid.best_parent:
            documents.append(
                hybrid.best_parent
            )

        documents.extend(
            hybrid.related_children
        )

        selected = _dedupe(
            documents
        )

    elif (
        route
        .retrieve_multiple_targets
    ):
        selected = _multi_target(
            hybrid
        )

    else:
        selected = _focused(
            hybrid
        )

    return IntentRetrievalResult(
        original_query=query,
        retrieval_query=(
            retrieval_query
        ),
        classification=(
            classification
        ),
        route=route,
        selected_documents=(
            selected
        ),
        best_parent=(
            hybrid.best_parent
        ),
        related_children=(
            hybrid.related_children
        ),
    )
