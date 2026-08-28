from __future__ import annotations

"""
Pytest test for the generic change-detection module.

Purpose
-------
This test verifies that snapshot comparison correctly identifies:

    1. Added records
    2. Modified records
    3. Removed records
    4. Unchanged records

Important
---------
This is a controlled local test.

It does NOT:

    - fetch the IKEA website
    - call OpenAI
    - generate embeddings
    - modify ChromaDB
    - modify the production snapshot
    - write change reports

The test reads only these fixture files:

    tests/data/previous_snapshot.json
    tests/data/current_snapshot.json
"""

import json
from pathlib import Path

from backend.a07_change_detection.a07_2_snapshot_comparator import (
    compare_snapshots,
)

# ============================================================
# TEST DATA PATHS
# ============================================================
#
# __file__
#     = tests/test_a01_change_detection.py
#
# Path(__file__).parent
#     = tests/
#
# Therefore:
#
#     tests/data/previous_snapshot.json
#     tests/data/current_snapshot.json
#
# No machine-specific absolute path is hard-coded.
# ============================================================

TEST_DATA_DIRECTORY = Path(__file__).resolve().parent / "data"

PREVIOUS_SNAPSHOT_PATH = TEST_DATA_DIRECTORY / "previous_snapshot.json"

CURRENT_SNAPSHOT_PATH = TEST_DATA_DIRECTORY / "current_snapshot.json"


# ============================================================
# JSON FIXTURE LOADER
# ============================================================


def load_json_records(
    path: Path,
) -> list[dict]:
    """
    Load one test snapshot from JSON.

    Parameters
    ----------
    path:
        Path to a controlled JSON fixture.

    Returns
    -------
    list[dict]
        The records contained in the test snapshot.

    Raises
    ------
    FileNotFoundError
        If the fixture file does not exist.

    ValueError
        If the JSON root is not a list.

    Why validate the structure?
    ---------------------------
    The snapshot comparator expects:

        [
            {...},
            {...}
        ]

    rather than:

        {
            "records": [...]
        }

    A test should fail clearly if the fixture itself is malformed.
    """

    if not path.exists():

        raise FileNotFoundError(f"Test snapshot does not exist: {path}")

    with path.open(
        "r",
        encoding="utf-8",
    ) as file:

        records = json.load(file)

    if not isinstance(
        records,
        list,
    ):

        raise ValueError("Test snapshot must contain a JSON list: " f"{path}")

    return records


# ============================================================
# PYTEST TEST
# ============================================================
#
# IMPORTANT:
#
# Pytest discovers test functions whose names normally start with:
#
#     test_
#
# Previous version:
#
#     def main():
#
# That works if the file is executed directly:
#
#     python tests\test_a01_change_detection.py
#
# but Pytest does NOT automatically treat main() as a test.
#
# New version:
#
#     def test_change_detection_states():
#
# Therefore:
#
#     python -m pytest -q
#
# can discover and execute it automatically.
# ============================================================


def test_change_detection_states() -> None:
    """
    Verify all four change-detection states.

    Expected controlled fixture behavior:

        previous snapshot:
            3 records

        current snapshot:
            3 records

        comparison:
            added     = 1
            modified  = 1
            removed   = 1
            unchanged = 1
    """

    # ========================================================
    # STEP 1 - LOAD PREVIOUS TEST SNAPSHOT
    # ========================================================

    previous_records = load_json_records(PREVIOUS_SNAPSHOT_PATH)

    # ========================================================
    # STEP 2 - LOAD CURRENT TEST SNAPSHOT
    # ========================================================

    current_records = load_json_records(CURRENT_SNAPSHOT_PATH)

    # ========================================================
    # STEP 3 - COMPARE THE TWO SNAPSHOTS
    # ========================================================

    comparison = compare_snapshots(
        previous_records=(previous_records),
        current_records=(current_records),
    )

    # ========================================================
    # STEP 4 - BASIC RECORD COUNTS
    # ========================================================

    assert comparison.previous_count == 3

    assert comparison.current_count == 3

    # ========================================================
    # STEP 5 - CHANGE CATEGORY COUNTS
    # ========================================================

    assert len(comparison.added) == 1

    assert len(comparison.modified) == 1

    assert len(comparison.removed) == 1

    assert len(comparison.unchanged) == 1

    # ========================================================
    # STEP 6 - VERIFY ADDED RECORD
    # ========================================================

    assert comparison.added[0]["faq_id"] == "faq_004"

    # ========================================================
    # STEP 7 - VERIFY REMOVED RECORD
    # ========================================================

    assert comparison.removed[0]["faq_id"] == "faq_003"

    # ========================================================
    # STEP 8 - VERIFY MODIFIED RECORD
    # ========================================================

    assert comparison.modified[0].record_id == "faq_002"

    # The test fixture intentionally changes the answer field.
    assert "answer" in comparison.modified[0].changed_fields

    # ========================================================
    # STEP 9 - VERIFY UNCHANGED RECORD
    # ========================================================

    assert comparison.unchanged[0]["faq_id"] == "faq_001"
