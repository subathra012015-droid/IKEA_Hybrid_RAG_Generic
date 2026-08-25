from __future__ import annotations

from backend.a03_processing.a03_4_pipeline import (
    run_processing,
)
from backend.a04_retrieval.a04_7_pipeline import (
    HybridRetrievalPipeline,
)
from backend.a05_rag.a05_9_pipeline import (
    ConversationalAssistant,
)
from backend.a06_runtime.a06_1_snapshot_loader import (
    load_snapshot,
)


def build_chat_assistant() -> ConversationalAssistant:
    records = load_snapshot()

    knowledge = run_processing(
        records
    )

    retrieval = HybridRetrievalPipeline(
        parent_documents=(
            knowledge[
                "parents"
            ]
        ),
        child_documents=(
            knowledge[
                "children"
            ]
        ),
    )

    retrieval.initialize()

    return ConversationalAssistant(
        retrieval
    )
