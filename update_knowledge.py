from backend.a01_config.a01_4_logging import configure_logging
from backend.a02_ingestion.a02_5_pipeline import run_ingestion
from backend.a03_processing.a03_4_pipeline import run_processing
from backend.a04_retrieval.a04_7_pipeline import HybridRetrievalPipeline


def main() -> None:
    configure_logging()

    print("=" * 70)
    print("HYBRID RAG KNOWLEDGE UPDATE")
    print("=" * 70)

    valid_records = run_ingestion()
    knowledge = run_processing(valid_records)

    retrieval = HybridRetrievalPipeline(
        parent_documents=knowledge["parents"],
        child_documents=knowledge["children"],
    )

    result = retrieval.initialize()

    print()
    print("=" * 70)
    print("UPDATE SUMMARY")
    print("=" * 70)
    print(f"Validated records: {len(valid_records)}")
    print(f"Parents: {len(knowledge['parents'])}")
    print(f"Children: {len(knowledge['children'])}")
    print(f"Parent embeddings created: {result['parent_documents_embedded']}")
    print(f"Child embeddings created: {result['child_documents_embedded']}")


if __name__ == "__main__":
    main()
