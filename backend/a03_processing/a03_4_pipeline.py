from __future__ import annotations

import logging

from backend.a03_processing.a03_1_document_builder import (
    build_complete_documents,
)
from backend.a03_processing.a03_2_adaptive_chunker import (
    create_child_documents,
)
from backend.a03_processing.a03_3_parent_child_map import (
    build_parent_child_map,
)

logger = logging.getLogger(__name__)


def run_processing(records: list[dict]) -> dict:
    parents = build_complete_documents(records)
    children = create_child_documents(parents)
    parent_child_map = build_parent_child_map(parents, children)

    logger.info(
        "Processing completed: parents=%s children=%s",
        len(parents),
        len(children),
    )

    return {
        "parents": parents,
        "children": children,
        "parent_child_map": parent_child_map,
    }
