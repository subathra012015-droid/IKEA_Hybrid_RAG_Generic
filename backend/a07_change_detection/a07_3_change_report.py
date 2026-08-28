from __future__ import annotations

import json

from datetime import datetime

from pathlib import Path


from backend.a01_config.a01_3_config_loader import (
    get_config,
)


from backend.a07_change_detection.a07_2_snapshot_comparator import (
    SnapshotComparisonResult,
)

# ============================================================
# SERIALIZATION
# ============================================================


def comparison_to_dict(
    comparison: SnapshotComparisonResult,
) -> dict:
    """
    Convert comparison result into a generic report structure.
    """

    config = get_config().change_detection.change_detection.get(
        "reporting",
        {},
    )

    include_full_records = bool(
        config.get(
            "include_full_records",
            True,
        )
    )

    modified_records = []

    for item in comparison.modified:

        payload = {
            "record_id": (item.record_id),
            "changed_fields": (item.changed_fields),
            "previous_hash": (item.previous_hash),
            "current_hash": (item.current_hash),
        }

        if include_full_records:

            payload["previous_record"] = item.previous_record

            payload["current_record"] = item.current_record

        modified_records.append(payload)

    return {
        "generated_at": (datetime.now().astimezone().isoformat()),
        "summary": {
            "previous_count": (comparison.previous_count),
            "current_count": (comparison.current_count),
            "added": len(comparison.added),
            "modified": len(comparison.modified),
            "removed": len(comparison.removed),
            "unchanged": len(comparison.unchanged),
            "previous_snapshot_exists": (comparison.previous_snapshot_exists),
        },
        "added": (comparison.added if include_full_records else []),
        "removed": (comparison.removed if include_full_records else []),
        "modified": (modified_records),
    }


# ============================================================
# WRITE REPORT
# ============================================================


def write_change_report(
    comparison: SnapshotComparisonResult,
) -> list[Path]:
    """
    Create:

        latest_change_report.json

    and optionally:

        change_report_<timestamp>.json
    """

    config = get_config().change_detection.change_detection.get(
        "reporting",
        {},
    )

    if not config.get(
        "enabled",
        True,
    ):

        return []

    report_directory = Path(
        config.get(
            "directory",
            "data/change_reports",
        )
    )

    report_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    payload = comparison_to_dict(comparison)

    pretty_json = bool(
        config.get(
            "pretty_json",
            True,
        )
    )

    indent = 2 if pretty_json else None

    generated_paths = []

    # ========================================================
    # LATEST
    # ========================================================

    latest_path = report_directory / str(
        config.get(
            "latest_filename",
            "latest_change_report.json",
        )
    )

    with latest_path.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            payload,
            file,
            ensure_ascii=False,
            indent=indent,
        )

    generated_paths.append(latest_path)

    # ========================================================
    # HISTORY
    # ========================================================

    if config.get(
        "timestamped_reports",
        True,
    ):

        timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")

        historical_path = report_directory / (f"change_report_" f"{timestamp}.json")

        with historical_path.open(
            "w",
            encoding="utf-8",
        ) as file:

            json.dump(
                payload,
                file,
                ensure_ascii=False,
                indent=indent,
            )

        generated_paths.append(historical_path)

    return generated_paths
