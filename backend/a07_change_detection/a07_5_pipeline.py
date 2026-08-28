from __future__ import annotations

import logging
import shutil

from dataclasses import dataclass

from datetime import datetime

from pathlib import Path


from backend.a01_config.a01_3_config_loader import (
    get_config,
)


from backend.a02_ingestion.a02_5_snapshot_writer import (
    save_snapshot,
)


from backend.a07_change_detection.a07_2_snapshot_comparator import (
    SnapshotComparisonResult,
    load_previous_snapshot,
    compare_snapshots,
)


from backend.a07_change_detection.a07_3_change_report import (
    write_change_report,
)


from backend.a07_change_detection.a07_4_vector_sync import (
    VectorSyncResult,
    synchronize_stale_vectors,
)

logger = logging.getLogger(__name__)


# ============================================================
# RESULT
# ============================================================


@dataclass
class ChangeDetectionPipelineResult:
    comparison: SnapshotComparisonResult

    vector_sync: VectorSyncResult

    report_paths: list[Path]

    snapshot_path: Path

    previous_backup_path: Path | None


# ============================================================
# SNAPSHOT BACKUP
# ============================================================


def backup_previous_snapshot() -> Path | None:
    """
    Back up previous snapshot before replacement.
    """

    config = get_config()

    snapshot_config = config.change_detection.change_detection.get(
        "snapshot",
        {},
    )

    if not snapshot_config.get(
        "backup_previous",
        True,
    ):

        return None

    source_path = Path(config.app.storage["snapshot_path"])

    if not source_path.exists():

        return None

    backup_directory = Path(
        snapshot_config.get(
            "backup_directory",
            "data/snapshots/history",
        )
    )

    backup_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")

    backup_path = backup_directory / (
        source_path.stem + "_" + timestamp + source_path.suffix
    )

    shutil.copy2(
        source_path,
        backup_path,
    )

    return backup_path


# ============================================================
# PIPELINE
# ============================================================


def run_change_detection(
    current_records: list[dict],
) -> ChangeDetectionPipelineResult:
    """
    Generic change-detection pipeline.

    1. Load previous snapshot
    2. Compare normalized records
    3. Generate report
    4. Synchronize stale vectors
    5. Back up previous snapshot
    6. Save current snapshot
    """

    config = get_config().change_detection.change_detection

    enabled = bool(
        config.get(
            "enabled",
            True,
        )
    )

    previous_records = load_previous_snapshot() if enabled else []

    comparison = compare_snapshots(
        previous_records=(previous_records),
        current_records=(current_records),
    )

    logger.info(
        (
            "Knowledge comparison: "
            "previous=%s "
            "current=%s "
            "added=%s "
            "modified=%s "
            "removed=%s "
            "unchanged=%s"
        ),
        comparison.previous_count,
        comparison.current_count,
        len(comparison.added),
        len(comparison.modified),
        len(comparison.removed),
        len(comparison.unchanged),
    )

    report_paths = write_change_report(comparison) if enabled else []

    vector_sync = (
        synchronize_stale_vectors(comparison) if enabled else VectorSyncResult()
    )

    previous_backup_path = backup_previous_snapshot()

    snapshot_path = save_snapshot(current_records)

    return ChangeDetectionPipelineResult(
        comparison=(comparison),
        vector_sync=(vector_sync),
        report_paths=(report_paths),
        snapshot_path=(snapshot_path),
        previous_backup_path=(previous_backup_path),
    )
