from __future__ import annotations

import hashlib
import json
from functools import lru_cache

import chromadb
from langchain_core.documents import Document

from backend.a01_config.a01_3_config_loader import get_config
from backend.a04_retrieval.a04_1_embeddings import get_embedding_model


def _content_hash(document: Document) -> str:
    payload = {
        "text": document.page_content,
        "metadata": document.metadata,
    }
    raw = json.dumps(payload, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _doc_id(document: Document) -> str:
    if document.metadata.get("document_type") == "child":
        return (
            f"{document.metadata['parent_faq_id']}"
            f"_chunk_{document.metadata.get('chunk_index', 0)}"
        )
    return f"{document.metadata['faq_id']}_parent"


@lru_cache(maxsize=1)
def get_client():
    path = get_config().app.storage["chroma_directory"]
    return chromadb.PersistentClient(path=path)


def get_collection(document_type: str):
    storage = get_config().app.storage
    name = (
        storage["parent_collection"]
        if document_type == "parent"
        else storage["child_collection"]
    )
    return get_client().get_or_create_collection(name=name)


def index_documents(
    documents: list[Document],
    document_type: str,
) -> dict:
    collection = get_collection(document_type)
    model = get_embedding_model()

    existing = {}
    if collection.count():
        data = collection.get(include=["metadatas"])
        for doc_id, metadata in zip(data["ids"], data["metadatas"]):
            existing[doc_id] = metadata or {}

    changed_docs = []
    changed_ids = []
    changed_hashes = []

    unchanged = 0
    changed_count = 0
    new_count = 0

    for document in documents:
        doc_id = _doc_id(document)
        digest = _content_hash(document)
        old_hash = str(existing.get(doc_id, {}).get("content_hash", ""))

        if old_hash == digest:
            unchanged += 1
            continue

        if doc_id in existing:
            changed_count += 1
        else:
            new_count += 1

        changed_docs.append(document)
        changed_ids.append(doc_id)
        changed_hashes.append(digest)

    if changed_docs:
        vectors = model.embed_documents(
            [doc.page_content for doc in changed_docs]
        )

        metadatas = []
        for document, digest in zip(changed_docs, changed_hashes):
            metadata = {
                key: (
                    value
                    if isinstance(value, (str, int, float, bool)) or value is None
                    else json.dumps(value, ensure_ascii=False)
                )
                for key, value in document.metadata.items()
            }
            metadata["content_hash"] = digest
            metadatas.append(metadata)

        collection.upsert(
            ids=changed_ids,
            documents=[doc.page_content for doc in changed_docs],
            embeddings=vectors,
            metadatas=metadatas,
        )

    return {
        "documents_received": len(documents),
        "new_documents": new_count,
        "changed_documents": changed_count,
        "unchanged_documents": unchanged,
        "documents_embedded": len(changed_docs),
    }


def query_by_vector(
    vector: list[float],
    document_type: str,
    top_k: int,
) -> list[tuple[Document, float]]:
    collection = get_collection(document_type)

    result = collection.query(
        query_embeddings=[vector],
        n_results=top_k,
        include=["documents", "metadatas", "distances"],
    )

    documents = result["documents"][0] if result["documents"] else []
    metadatas = result["metadatas"][0] if result["metadatas"] else []
    distances = result["distances"][0] if result["distances"] else []

    return [
        (
            Document(
                page_content=text,
                metadata=metadata or {},
            ),
            float(distance),
        )
        for text, metadata, distance in zip(
            documents,
            metadatas,
            distances,
        )
    ]


def get_children_for_parent(
    parent_faq_id: str,
) -> list[Document]:
    collection = get_collection("child")

    result = collection.get(
        where={"parent_faq_id": parent_faq_id},
        include=["documents", "metadatas"],
    )

    docs = [
        Document(
            page_content=text,
            metadata=metadata or {},
        )
        for text, metadata in zip(
            result["documents"],
            result["metadatas"],
        )
    ]

    return sorted(
        docs,
        key=lambda doc: int(
            doc.metadata.get("chunk_index", 0)
        ),
    )
