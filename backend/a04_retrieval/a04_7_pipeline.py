from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

from langchain_core.documents import Document

from backend.a01_config.a01_3_config_loader import (
    get_config,
)
from backend.a04_retrieval.a04_2_chroma_store import (
    index_documents,
)
from backend.a04_retrieval.a04_3_bm25_index import (
    BM25Index,
)
from backend.a04_retrieval.a04_6_hybrid_retriever import (
    hybrid_retrieve,
)


class HybridRetrievalPipeline:
    def __init__(
        self,
        parent_documents: list[Document],
        child_documents: list[Document],
    ) -> None:
        self.parent_documents = parent_documents
        self.child_documents = child_documents
        self.parent_bm25: BM25Index | None = None
        self.child_bm25: BM25Index | None = None
        self.is_ready = False

    def initialize(self) -> dict:
        parent_result = index_documents(
            self.parent_documents,
            "parent",
        )

        child_result = index_documents(
            self.child_documents,
            "child",
        )

        parallel = bool(
            get_config()
            .performance
            .startup
            .get(
                "build_bm25_parallel",
                True,
            )
        )

        if parallel:
            with ThreadPoolExecutor(
                max_workers=2
            ) as pool:
                future_parent = pool.submit(
                    BM25Index,
                    self.parent_documents,
                    "parent",
                )

                future_child = pool.submit(
                    BM25Index,
                    self.child_documents,
                    "child",
                )

                self.parent_bm25 = (
                    future_parent.result()
                )
                self.child_bm25 = (
                    future_child.result()
                )
        else:
            self.parent_bm25 = BM25Index(
                self.parent_documents,
                "parent",
            )

            self.child_bm25 = BM25Index(
                self.child_documents,
                "child",
            )

        self.is_ready = True

        return {
            "parent_documents": len(
                self.parent_documents
            ),
            "child_documents": len(
                self.child_documents
            ),
            "parent_documents_embedded": (
                parent_result[
                    "documents_embedded"
                ]
            ),
            "child_documents_embedded": (
                child_result[
                    "documents_embedded"
                ]
            ),
            "ready": True,
        }

    def retrieve(
        self,
        query: str,
    ):
        if (
            not self.is_ready
            or self.parent_bm25 is None
            or self.child_bm25 is None
        ):
            raise RuntimeError(
                "Hybrid retrieval pipeline "
                "is not initialized."
            )

        return hybrid_retrieve(
            query=query,
            parent_bm25=self.parent_bm25,
            child_bm25=self.child_bm25,
        )
