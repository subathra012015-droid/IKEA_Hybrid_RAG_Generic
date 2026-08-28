"""
Knowledge update entry point.

Purpose:

    Fetch current website content
        ->
    validate it
        ->
    compare against previous snapshot
        ->
    detect changes
        ->
    STOP EARLY when nothing changed

If knowledge changed:

    process records
        ->
    update vector store
        ->
    rebuild runtime retrieval structures

Main optimization added here:

    A no-change update must NOT continue through expensive or
    unnecessary downstream work.
"""

from backend.a01_config.a01_4_logging import (
    configure_logging,
)

from backend.a02_ingestion.a02_7_pipeline import (
    run_ingestion,
)

from backend.a03_processing.a03_4_pipeline import (
    run_processing,
)

from backend.a04_retrieval.a04_7_pipeline import (
    HybridRetrievalPipeline,
)

from backend.a07_change_detection.a07_5_pipeline import (
    run_change_detection,
)

# ============================================================
# UPDATE-SUMMARY HELPER
# ============================================================


def _print_change_summary(
    ingestion_result,
    change_result,
) -> None:
    """
    Print the part of the update summary that is available
    regardless of whether knowledge actually changed.

    Keeping this in one helper avoids duplicating the summary
    code in both:
        no-change path
        changed-data path
    """

    comparison = change_result.comparison

    vector_sync = change_result.vector_sync

    print()

    print("=" * 70)

    print("UPDATE SUMMARY")

    print("=" * 70)

    print("Extracted records: " f"{len(ingestion_result.extracted_records)}")

    print("Validated records: " f"{len(ingestion_result.valid_records)}")

    print()

    print("Previous snapshot: " f"{comparison.previous_count}")

    print("Current snapshot: " f"{comparison.current_count}")

    print()

    print("Added: " f"{len(comparison.added)}")

    print("Modified: " f"{len(comparison.modified)}")

    print("Removed: " f"{len(comparison.removed)}")

    print("Unchanged: " f"{len(comparison.unchanged)}")

    print()

    print("Removed parent vectors: " f"{vector_sync.removed_parent_vectors}")

    print("Removed child vectors: " f"{vector_sync.removed_child_vectors}")

    print("Replaced modified child vectors: " f"{vector_sync.modified_child_vectors}")

    # --------------------------------------------------------
    # Previous snapshot backup information.
    # --------------------------------------------------------
    if change_result.previous_backup_path is not None:

        print()

        print("Previous snapshot backup: " f"{change_result.previous_backup_path}")

    # --------------------------------------------------------
    # Change-report paths.
    # --------------------------------------------------------
    if change_result.report_paths:

        print()

        print("Change reports:")

        for path in change_result.report_paths:

            print(f"  {path}")


# ============================================================
# MAIN UPDATE WORKFLOW
# ============================================================


def main() -> None:
    """
    Run one generic knowledge-update cycle.

    Execution flow:

        1. Configure logging

        2. Fetch / extract / validate source

        3. Compare with previous snapshot

        4. Detect:
              added
              modified
              removed
              unchanged

        5. If no records changed:
              STOP

        6. If records changed:
              build parent/child documents

        7. Incrementally update retrieval/vector store

        8. Print summary
    """

    # ========================================================
    # STEP 1 - LOGGING
    # ========================================================

    configure_logging()

    print("=" * 70)

    print("HYBRID RAG KNOWLEDGE UPDATE")

    print("=" * 70)

    # ========================================================
    # STEP 2 - INGEST CURRENT SOURCE
    # ========================================================

    ingestion_result = run_ingestion()

    valid_records = ingestion_result.valid_records

    # ========================================================
    # STEP 3 - CHANGE DETECTION
    #
    # The existing a07 pipeline is responsible for:
    #
    #   comparison
    #   vector cleanup
    #   snapshot handling
    #   reports
    #
    # We are not rewriting that architecture here.
    # ========================================================

    change_result = run_change_detection(valid_records)

    comparison = change_result.comparison

    # ========================================================
    # STEP 4 - CHECK WHETHER ANYTHING ACTUALLY CHANGED
    # ========================================================

    has_changes = bool(comparison.added or comparison.modified or comparison.removed)

    # ========================================================
    # STEP 5 - EARLY NO-CHANGE EXIT
    #
    # Previously:
    #
    #   change detection
    #       ->
    #   processing
    #       ->
    #   retrieval initialization
    #
    # even when:
    #
    #   added    = 0
    #   modified = 0
    #   removed  = 0
    #
    # Now:
    #
    #   no changes
    #       ->
    #   print summary
    #       ->
    #   STOP
    #
    # This saves unnecessary processing and initialization.
    # ========================================================

    if not has_changes:

        _print_change_summary(
            ingestion_result,
            change_result,
        )

        print()

        print("=" * 70)

        print("NO KNOWLEDGE CHANGES DETECTED")

        print("Processing, embedding, and retrieval " "initialization skipped.")

        print("=" * 70)

        return

    # ========================================================
    # STEP 6 - PROCESS CURRENT KNOWLEDGE
    #
    # Only executed when actual source content changed.
    # ========================================================

    knowledge = run_processing(valid_records)

    # ========================================================
    # STEP 7 - INITIALIZE / UPDATE RETRIEVAL
    #
    # The Chroma layer performs incremental indexing so
    # unchanged vectors do not need to be recreated.
    # ========================================================

    retrieval = HybridRetrievalPipeline(
        parent_documents=(knowledge["parents"]),
        child_documents=(knowledge["children"]),
    )

    indexing_result = retrieval.initialize()

    # ========================================================
    # STEP 8 - COMMON CHANGE SUMMARY
    # ========================================================

    _print_change_summary(
        ingestion_result,
        change_result,
    )

    # ========================================================
    # STEP 9 - PROCESSING / INDEXING SUMMARY
    #
    # These values are available only when the changed-data
    # path was executed.
    # ========================================================

    print()

    print("Parents: " f"{len(knowledge['parents'])}")

    print("Children: " f"{len(knowledge['children'])}")

    print()

    print(
        "Parent embeddings created: " f"{indexing_result['parent_documents_embedded']}"
    )

    print("Child embeddings created: " f"{indexing_result['child_documents_embedded']}")


# ============================================================
# SCRIPT ENTRY POINT
# ============================================================


if __name__ == "__main__":

    main()
