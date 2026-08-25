from __future__ import annotations

from langchain_core.documents import Document


def build_complete_documents(records: list[dict]) -> list[Document]:
    documents = []

    for record in records:
        content = (
            f"Question: {record['question']}\n\n"
            f"Answer: {record['answer']}"
        )

        documents.append(
            Document(
                page_content=content,
                metadata={
                    "faq_id": record["faq_id"],
                    "parent_faq_id": record["faq_id"],
                    "category": record.get("category", "General"),
                    "question": record["question"],
                    "source": record["source"],
                    "document_type": "parent",
                },
            )
        )

    return documents
