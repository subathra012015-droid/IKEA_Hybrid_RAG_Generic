from __future__ import annotations

import logging

from dataclasses import dataclass


from backend.a01_config.a01_3_config_loader import (
    get_config,
)


from backend.a04_retrieval.a04_2_chroma_store import (
    delete_parent_documents,
    delete_child_documents,
)


from backend.a07_change_detection.a07_1_record_hasher import (
    get_record_id,
)


from backend.a07_change_detection.a07_2_snapshot_comparator import (
    SnapshotComparisonResult,
)

logger = logging.getLogger(__name__)


# ============================================================
# RESULT
# ============================================================


@dataclass
class VectorSyncResult:
    removed_parent_vectors: int = 0

    removed_child_vectors: int = 0

    modified_child_vectors: int = 0


# ============================================================
# IDS
# ============================================================


def extract_record_ids(
    records: list[dict],
) -> list[str]:
    """
    Extract generic stable IDs.
    """

    values = []

    seen = set()

    for record in records:

        record_id = get_record_id(record)

        if not record_id:

            continue

        if record_id in seen:

            continue

        seen.add(record_id)

        values.append(record_id)

    return values


def extract_modified_ids(
    comparison: SnapshotComparisonResult,
) -> list[str]:
    """
    ModifiedRecord already contains its canonical ID.
    """

    values = []

    seen = set()

    for item in comparison.modified:

        record_id = str(item.record_id).strip()

        if not record_id or record_id in seen:

            continue

        seen.add(record_id)

        values.append(record_id)

    return values


# ============================================================
# SYNCHRONIZATION
# ============================================================


def synchronize_stale_vectors(
    comparison: SnapshotComparisonResult,
) -> VectorSyncResult:
    """
    Synchronize stale parent/child vectors.

    REMOVED:
        parent deleted
        children deleted

    MODIFIED:
        parent retained temporarily
        old children deleted

        parent is later replaced automatically by
        content-hash indexing.

    ADDED:
        normal indexing handles it.

    UNCHANGED:
        nothing happens.
    """

    config = get_config().change_detection.change_detection.get(
        "vector_sync",
        {},
    )

    if not config.get(
        "enabled",
        True,
    ):

        return VectorSyncResult()

    removed_ids = extract_record_ids(comparison.removed)

    modified_ids = extract_modified_ids(comparison)

    removed_parent_vectors = 0

    removed_child_vectors = 0

    modified_child_vectors = 0

    # ========================================================
    # REMOVED PARENTS
    # ========================================================

    if removed_ids and config.get(
        "remove_deleted_parents",
        True,
    ):

        removed_parent_vectors = delete_parent_documents(removed_ids)

    # ========================================================
    # REMOVED CHILDREN
    # ========================================================

    if removed_ids and config.get(
        "remove_deleted_children",
        True,
    ):

        removed_child_vectors = delete_child_documents(removed_ids)

    # ========================================================
    # MODIFIED CHILDREN
    # ========================================================

    if modified_ids and config.get(
        "remove_modified_children",
        True,
    ):

        modified_child_vectors = delete_child_documents(modified_ids)

    if not removed_ids and not modified_ids:

        logger.info("No stale vectors require cleanup.")

    logger.info(
        (
            "Vector synchronization completed: "
            "removed_parent_vectors=%s "
            "removed_child_vectors=%s "
            "modified_child_vectors=%s"
        ),
        removed_parent_vectors,
        removed_child_vectors,
        modified_child_vectors,
    )

    return VectorSyncResult(
        removed_parent_vectors=(removed_parent_vectors),
        removed_child_vectors=(removed_child_vectors),
        modified_child_vectors=(modified_child_vectors),
    )
