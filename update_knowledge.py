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


def main() -> None:
    """
    Full generic knowledge-update workflow.

    Execution order:

        1. Fetch knowledge source
        2. Extract records
        3. Validate records

        4. Compare against previous snapshot

        5. Detect:
               added
               modified
               removed
               unchanged

        6. Remove stale Chroma vectors

               removed parent
                   -> parent + children deleted

               modified parent
                   -> old children deleted

        7. Back up previous snapshot

        8. Save current snapshot

        9. Build current parent/child documents

       10. Incrementally update Chroma

               added
                   -> embed

               modified parent
                   -> re-embed

               modified children
                   -> embed fresh

               unchanged
                   -> skip
    """

    # ========================================================
    # LOGGING
    # ========================================================

    configure_logging()

    print("=" * 70)

    print("HYBRID RAG KNOWLEDGE UPDATE")

    print("=" * 70)

    # ========================================================
    # STEP 1 - INGESTION
    # ========================================================

    ingestion_result = run_ingestion()

    valid_records = ingestion_result.valid_records

    # ========================================================
    # STEP 2 - CHANGE DETECTION
    # ========================================================

    change_result = run_change_detection(valid_records)

    # ========================================================
    # STEP 3 - PROCESS CURRENT KNOWLEDGE
    # ========================================================

    knowledge = run_processing(valid_records)

    # ========================================================
    # STEP 4 - INITIALIZE / UPDATE RETRIEVAL
    # ========================================================

    retrieval = HybridRetrievalPipeline(
        parent_documents=(knowledge["parents"]),
        child_documents=(knowledge["children"]),
    )

    indexing_result = retrieval.initialize()

    # ========================================================
    # SUMMARY
    # ========================================================

    comparison = change_result.comparison

    vector_sync = change_result.vector_sync

    print()

    print("=" * 70)

    print("UPDATE SUMMARY")

    print("=" * 70)

    print(f"Extracted records: " f"{len(ingestion_result.extracted_records)}")

    print(f"Validated records: " f"{len(valid_records)}")

    print()

    print(f"Previous snapshot: " f"{comparison.previous_count}")

    print(f"Current snapshot: " f"{comparison.current_count}")

    print()

    print(f"Added: " f"{len(comparison.added)}")

    print(f"Modified: " f"{len(comparison.modified)}")

    print(f"Removed: " f"{len(comparison.removed)}")

    print(f"Unchanged: " f"{len(comparison.unchanged)}")

    print()

    print(f"Parents: " f"{len(knowledge['parents'])}")

    print(f"Children: " f"{len(knowledge['children'])}")

    print()

    print(
        f"Parent embeddings created: " f"{indexing_result['parent_documents_embedded']}"
    )

    print(
        f"Child embeddings created: " f"{indexing_result['child_documents_embedded']}"
    )

    print()

    print(f"Removed parent vectors: " f"{vector_sync.removed_parent_vectors}")

    print(f"Removed child vectors: " f"{vector_sync.removed_child_vectors}")

    print(f"Replaced modified child vectors: " f"{vector_sync.modified_child_vectors}")

    # ========================================================
    # SNAPSHOT BACKUP
    # ========================================================

    if change_result.previous_backup_path is not None:

        print()

        print(f"Previous snapshot backup: " f"{change_result.previous_backup_path}")

    # ========================================================
    # CHANGE REPORTS
    # ========================================================

    if change_result.report_paths:

        print()

        print("Change reports:")

        for path in change_result.report_paths:

            print(f"  {path}")


if __name__ == "__main__":
    main()
