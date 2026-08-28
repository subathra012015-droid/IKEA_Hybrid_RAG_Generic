from __future__ import annotations

import json

from dataclasses import (
    dataclass,
    field,
)

from pathlib import Path


from backend.a01_config.a01_3_config_loader import (
    get_config,
)


from backend.a07_change_detection.a07_1_record_hasher import (
    get_record_id,
    create_record_hash,
    determine_changed_fields,
)

# ============================================================
# MODIFIED RECORD
# ============================================================


@dataclass
class ModifiedRecord:
    record_id: str

    previous_record: dict

    current_record: dict

    changed_fields: list[str]

    previous_hash: str

    current_hash: str


# ============================================================
# COMPARISON RESULT
# ============================================================


@dataclass
class SnapshotComparisonResult:
    previous_count: int = 0

    current_count: int = 0

    added: list[dict] = field(default_factory=list)

    removed: list[dict] = field(default_factory=list)

    modified: list[ModifiedRecord] = field(default_factory=list)

    unchanged: list[dict] = field(default_factory=list)

    previous_snapshot_exists: bool = False


# ============================================================
# LOAD PREVIOUS SNAPSHOT
# ============================================================


def load_previous_snapshot() -> list[dict]:
    """
    Load current persisted snapshot.

    First run:
        no snapshot
        -> []
    """

    snapshot_path = Path(get_config().app.storage["snapshot_path"])

    if not snapshot_path.exists():

        return []

    with snapshot_path.open(
        "r",
        encoding="utf-8",
    ) as file:

        payload = json.load(file)

    if not isinstance(
        payload,
        list,
    ):

        raise ValueError("Snapshot must contain " "a JSON list.")

    return payload


# ============================================================
# BUILD INDEX
# ============================================================


def build_record_index(
    records: list[dict],
) -> dict[str, dict]:
    """
    Build:

        record_id -> record

    Duplicate stable IDs are rejected because
    change detection cannot safely compare them.
    """

    index: dict[
        str,
        dict,
    ] = {}

    for record in records:

        record_id = get_record_id(record)

        if not record_id:

            raise ValueError(
                "Record is missing configured " "change-detection identity."
            )

        if record_id in index:

            raise ValueError(
                f"Duplicate change-detection " f"identity detected: " f"{record_id}"
            )

        index[record_id] = record

    return index


# ============================================================
# COMPARE SNAPSHOTS
# ============================================================


def compare_snapshots(
    previous_records: list[dict],
    current_records: list[dict],
) -> SnapshotComparisonResult:
    """
    Generic comparison algorithm.

    Rules:

        old missing + new present
            -> ADDED

        old present + new missing
            -> REMOVED

        same ID + same hash
            -> UNCHANGED

        same ID + different hash
            -> MODIFIED
    """

    previous_index = build_record_index(previous_records)

    current_index = build_record_index(current_records)

    previous_ids = set(previous_index.keys())

    current_ids = set(current_index.keys())

    result = SnapshotComparisonResult(
        previous_count=len(previous_records),
        current_count=len(current_records),
        previous_snapshot_exists=bool(previous_records),
    )

    # ========================================================
    # ADDED
    # ========================================================

    for record_id in sorted(current_ids - previous_ids):

        result.added.append(current_index[record_id])

    # ========================================================
    # REMOVED
    # ========================================================

    for record_id in sorted(previous_ids - current_ids):

        result.removed.append(previous_index[record_id])

    # ========================================================
    # EXISTING IDs
    # ========================================================

    for record_id in sorted(previous_ids & current_ids):

        previous_record = previous_index[record_id]

        current_record = current_index[record_id]

        previous_hash = create_record_hash(previous_record)

        current_hash = create_record_hash(current_record)

        # ----------------------------------------------------
        # UNCHANGED
        # ----------------------------------------------------

        if previous_hash == current_hash:

            result.unchanged.append(current_record)

            continue

        # ----------------------------------------------------
        # MODIFIED
        # ----------------------------------------------------

        changed_fields = determine_changed_fields(
            previous_record,
            current_record,
        )

        result.modified.append(
            ModifiedRecord(
                record_id=(record_id),
                previous_record=(previous_record),
                current_record=(current_record),
                changed_fields=(changed_fields),
                previous_hash=(previous_hash),
                current_hash=(current_hash),
            )
        )

    return result
