from __future__ import annotations

import json

from pathlib import Path


from backend.a07_change_detection.a07_2_snapshot_comparator import (
    compare_snapshots,
)

# ============================================================
# TEST DATA PATHS
# ============================================================


TEST_DATA_DIRECTORY = Path(__file__).parent / "data"


PREVIOUS_SNAPSHOT_PATH = TEST_DATA_DIRECTORY / "previous_snapshot.json"


CURRENT_SNAPSHOT_PATH = TEST_DATA_DIRECTORY / "current_snapshot.json"


# ============================================================
# JSON LOADER
# ============================================================


def load_json_records(
    path: Path,
) -> list[dict]:
    """
    Load JSON test records.

    This test reads only controlled fixture files.

    It does not:
        fetch a website
        call OpenAI
        modify ChromaDB
        modify the production snapshot
    """

    with path.open(
        "r",
        encoding="utf-8",
    ) as file:

        records = json.load(file)

    if not isinstance(
        records,
        list,
    ):

        raise ValueError(f"Test snapshot must contain a list: " f"{path}")

    return records


# ============================================================
# MAIN TEST
# ============================================================


def main() -> None:
    """
    Verify all four change-detection states:

        unchanged
        modified
        removed
        added
    """

    previous_records = load_json_records(PREVIOUS_SNAPSHOT_PATH)

    current_records = load_json_records(CURRENT_SNAPSHOT_PATH)

    comparison = compare_snapshots(
        previous_records=(previous_records),
        current_records=(current_records),
    )

    # ========================================================
    # SUMMARY
    # ========================================================

    print("=" * 70)

    print("CHANGE DETECTION TEST")

    print("=" * 70)

    print()

    print(f"Previous records: " f"{comparison.previous_count}")

    print(f"Current records: " f"{comparison.current_count}")

    print()

    print(f"Added: " f"{len(comparison.added)}")

    print(f"Modified: " f"{len(comparison.modified)}")

    print(f"Removed: " f"{len(comparison.removed)}")

    print(f"Unchanged: " f"{len(comparison.unchanged)}")

    # ========================================================
    # ADDED
    # ========================================================

    print()

    print("=" * 70)

    print("ADDED RECORDS")

    print("=" * 70)

    for record in comparison.added:

        print(f"ID: " f"{record.get('faq_id')}")

        print(f"Question: " f"{record.get('question')}")

        print()

    # ========================================================
    # MODIFIED
    # ========================================================

    print("=" * 70)

    print("MODIFIED RECORDS")

    print("=" * 70)

    for item in comparison.modified:

        print(f"ID: " f"{item.record_id}")

        print(f"Changed fields: " f"{item.changed_fields}")

        print()

        print("Previous answer:")

        print(
            item.previous_record.get(
                "answer",
                "",
            )
        )

        print()

        print("Current answer:")

        print(
            item.current_record.get(
                "answer",
                "",
            )
        )

        print()

    # ========================================================
    # REMOVED
    # ========================================================

    print("=" * 70)

    print("REMOVED RECORDS")

    print("=" * 70)

    for record in comparison.removed:

        print(f"ID: " f"{record.get('faq_id')}")

        print(f"Question: " f"{record.get('question')}")

        print()

    # ========================================================
    # UNCHANGED
    # ========================================================

    print("=" * 70)

    print("UNCHANGED RECORDS")

    print("=" * 70)

    for record in comparison.unchanged:

        print(f"ID: " f"{record.get('faq_id')}")

        print(f"Question: " f"{record.get('question')}")

        print()

    # ========================================================
    # ASSERTIONS
    # ========================================================

    assert comparison.previous_count == 3

    assert comparison.current_count == 3

    assert len(comparison.added) == 1

    assert len(comparison.modified) == 1

    assert len(comparison.removed) == 1

    assert len(comparison.unchanged) == 1

    assert comparison.added[0]["faq_id"] == "faq_004"

    assert comparison.removed[0]["faq_id"] == "faq_003"

    assert comparison.modified[0].record_id == "faq_002"

    assert "answer" in (comparison.modified[0].changed_fields)

    assert comparison.unchanged[0]["faq_id"] == "faq_001"

    print("=" * 70)

    print("TEST RESULT: PASSED")

    print("=" * 70)


if __name__ == "__main__":
    main()
