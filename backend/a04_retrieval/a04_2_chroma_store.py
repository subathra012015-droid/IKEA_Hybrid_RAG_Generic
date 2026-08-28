from __future__ import annotations

import hashlib
import json

from functools import lru_cache

import chromadb

from langchain_core.documents import Document


from backend.a01_config.a01_3_config_loader import (
    get_config,
)

from backend.a04_retrieval.a04_1_embeddings import (
    get_embedding_model,
)

# ============================================================
# DOCUMENT CONTENT HASH
# ============================================================


def create_content_hash(
    document: Document,
) -> str:
    """
    Create a deterministic SHA256 hash for a document.

    The hash includes:
        - page content
        - metadata

    Purpose:

        unchanged document
            -> same hash
            -> no new embedding

        changed document
            -> new hash
            -> re-embed
    """

    payload = {
        "text": document.page_content,
        "metadata": document.metadata,
    }

    serialized = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
    )

    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


# ============================================================
# DOCUMENT ID
# ============================================================


def create_document_id(
    document: Document,
) -> str:
    """
    Create stable Chroma document IDs.

    Parent:

        <faq_id>_parent

    Child:

        <parent_faq_id>_chunk_<chunk_index>
    """

    document_type = str(
        document.metadata.get(
            "document_type",
            "",
        )
    )

    if document_type == "child":

        parent_faq_id = str(
            document.metadata.get(
                "parent_faq_id",
                "",
            )
        ).strip()

        chunk_index = int(
            document.metadata.get(
                "chunk_index",
                0,
            )
        )

        if not parent_faq_id:

            raise ValueError("Child document is missing " "'parent_faq_id'.")

        return f"{parent_faq_id}" f"_chunk_" f"{chunk_index}"

    faq_id = str(
        document.metadata.get(
            "faq_id",
            "",
        )
    ).strip()

    if not faq_id:

        raise ValueError("Parent document is missing " "'faq_id'.")

    return f"{faq_id}_parent"


# ============================================================
# CHROMA CLIENT
# ============================================================


@lru_cache(maxsize=1)
def get_client():
    """
    Create and cache the persistent Chroma client.
    """

    config = get_config()

    persist_directory = str(config.app.storage["chroma_directory"])

    return chromadb.PersistentClient(path=persist_directory)


# ============================================================
# CHROMA COLLECTION
# ============================================================


def get_collection(
    document_type: str,
):
    """
    Return the configured parent or child Chroma collection.
    """

    config = get_config()

    storage_config = config.app.storage

    if document_type == "parent":

        collection_name = str(storage_config["parent_collection"])

    elif document_type == "child":

        collection_name = str(storage_config["child_collection"])

    else:

        raise ValueError("document_type must be " "'parent' or 'child'.")

    return get_client().get_or_create_collection(name=collection_name)


# ============================================================
# METADATA NORMALIZATION
# ============================================================


def normalize_metadata(
    metadata: dict,
) -> dict:
    """
    Chroma metadata values must be simple scalar values.

    Any complex Python value is converted to JSON text.
    """

    normalized = {}

    for (
        key,
        value,
    ) in metadata.items():

        if isinstance(
            value,
            (
                str,
                int,
                float,
                bool,
            ),
        ):

            normalized[key] = value

        elif value is None:

            # Chroma metadata should not rely on None.
            # Skip the field instead.
            continue

        else:

            normalized[key] = json.dumps(
                value,
                ensure_ascii=False,
                sort_keys=True,
            )

    return normalized


# ============================================================
# LOAD EXISTING INDEX METADATA
# ============================================================


def get_existing_document_metadata(
    document_type: str,
) -> dict[str, dict]:
    """
    Return:

        {
            document_id: metadata,
            ...
        }

    Used to detect:
        new
        changed
        unchanged
    """

    collection = get_collection(document_type)

    if collection.count() == 0:

        return {}

    result = collection.get(
        include=[
            "metadatas",
        ]
    )

    document_ids = (
        result.get(
            "ids",
            [],
        )
        or []
    )

    metadatas = (
        result.get(
            "metadatas",
            [],
        )
        or []
    )

    return {
        document_id: (metadata or {})
        for (
            document_id,
            metadata,
        ) in zip(
            document_ids,
            metadatas,
        )
    }


# ============================================================
# INDEX DOCUMENTS
# ============================================================


def index_documents(
    documents: list[Document],
    document_type: str,
) -> dict:
    """
    Incrementally index documents in Chroma.

    Only:
        new
        changed

    documents are embedded.

    Unchanged documents are skipped.

    Returns statistics:

        documents_received
        new_documents
        changed_documents
        unchanged_documents
        documents_embedded
    """

    if document_type not in {
        "parent",
        "child",
    }:

        raise ValueError("document_type must be " "'parent' or 'child'.")

    collection = get_collection(document_type)

    embedding_model = get_embedding_model()

    existing_metadata = get_existing_document_metadata(document_type)

    documents_to_embed: list[Document] = []

    document_ids: list[str] = []

    document_hashes: list[str] = []

    new_documents = 0

    changed_documents = 0

    unchanged_documents = 0

    # ========================================================
    # DETECT NEW / CHANGED / UNCHANGED
    # ========================================================

    for document in documents:

        document_id = create_document_id(document)

        current_hash = create_content_hash(document)

        existing = existing_metadata.get(document_id)

        if existing is None:

            new_documents += 1

            documents_to_embed.append(document)

            document_ids.append(document_id)

            document_hashes.append(current_hash)

            continue

        previous_hash = str(
            existing.get(
                "content_hash",
                "",
            )
        )

        if previous_hash == current_hash:

            unchanged_documents += 1

            continue

        changed_documents += 1

        documents_to_embed.append(document)

        document_ids.append(document_id)

        document_hashes.append(current_hash)

    # ========================================================
    # EMBED ONLY REQUIRED DOCUMENTS
    # ========================================================

    if documents_to_embed:

        texts = [document.page_content for document in documents_to_embed]

        embeddings = embedding_model.embed_documents(texts)

        metadatas = []

        for (
            document,
            content_hash,
        ) in zip(
            documents_to_embed,
            document_hashes,
        ):

            metadata = normalize_metadata(document.metadata)

            metadata["content_hash"] = content_hash

            metadatas.append(metadata)

        collection.upsert(
            ids=document_ids,
            documents=texts,
            embeddings=embeddings,
            metadatas=metadatas,
        )

    return {
        "documents_received": len(documents),
        "new_documents": (new_documents),
        "changed_documents": (changed_documents),
        "unchanged_documents": (unchanged_documents),
        "documents_embedded": len(documents_to_embed),
    }


# ============================================================
# SEMANTIC VECTOR SEARCH
# ============================================================


def query_by_vector(
    vector: list[float],
    document_type: str,
    top_k: int,
) -> list[
    tuple[
        Document,
        float,
    ]
]:
    """
    Search Chroma using an already-created query vector.

    IMPORTANT:

    The query is embedded outside this function.

    This allows one query embedding to be reused for:

        parent semantic search
        child semantic search
    """

    if top_k <= 0:

        return []

    collection = get_collection(document_type)

    if collection.count() == 0:

        return []

    number_of_results = min(
        top_k,
        collection.count(),
    )

    result = collection.query(
        query_embeddings=[vector],
        n_results=(number_of_results),
        include=[
            "documents",
            "metadatas",
            "distances",
        ],
    )

    document_groups = (
        result.get(
            "documents",
            [],
        )
        or []
    )

    metadata_groups = (
        result.get(
            "metadatas",
            [],
        )
        or []
    )

    distance_groups = (
        result.get(
            "distances",
            [],
        )
        or []
    )

    if not document_groups:

        return []

    documents = document_groups[0] or []

    metadatas = metadata_groups[0] if metadata_groups else []

    distances = distance_groups[0] if distance_groups else []

    results = []

    for (
        text,
        metadata,
        distance,
    ) in zip(
        documents,
        metadatas,
        distances,
    ):

        results.append(
            (
                Document(
                    page_content=(text or ""),
                    metadata=(metadata or {}),
                ),
                float(distance),
            )
        )

    return results


# ============================================================
# GET CHILDREN FOR A PARENT
# ============================================================


def get_children_for_parent(
    parent_faq_id: str,
) -> list[Document]:
    """
    Retrieve all child chunks belonging to one parent FAQ.

    Used when:
        enumeration
        parent expansion
        complete answer reconstruction
    """

    parent_faq_id = parent_faq_id.strip()

    if not parent_faq_id:

        return []

    collection = get_collection("child")

    if collection.count() == 0:

        return []

    result = collection.get(
        where={"parent_faq_id": parent_faq_id},
        include=[
            "documents",
            "metadatas",
        ],
    )

    documents = (
        result.get(
            "documents",
            [],
        )
        or []
    )

    metadatas = (
        result.get(
            "metadatas",
            [],
        )
        or []
    )

    children = [
        Document(
            page_content=(text or ""),
            metadata=(metadata or {}),
        )
        for (
            text,
            metadata,
        ) in zip(
            documents,
            metadatas,
        )
    ]

    # Restore original child order.
    return sorted(
        children,
        key=lambda document: int(
            document.metadata.get(
                "chunk_index",
                0,
            )
        ),
    )


# ============================================================
# DELETE PARENT DOCUMENTS
# ============================================================


def delete_parent_documents(
    parent_faq_ids: list[str],
) -> int:
    """
    Delete parent vectors for removed FAQ records.

    Returns number of requested parent vectors deleted.
    """

    clean_ids = [
        str(faq_id).strip() for faq_id in parent_faq_ids if str(faq_id).strip()
    ]

    if not clean_ids:

        return 0

    collection = get_collection("parent")

    document_ids = [f"{faq_id}_parent" for faq_id in clean_ids]

    collection.delete(ids=document_ids)

    return len(document_ids)


# ============================================================
# DELETE CHILD DOCUMENTS
# ============================================================


def delete_child_documents(
    parent_faq_ids: list[str],
) -> int:
    """
    Delete every child vector associated with the given
    parent FAQ IDs.

    We query by parent_faq_id rather than guessing how
    many old chunks existed.
    """

    clean_ids = [
        str(faq_id).strip() for faq_id in parent_faq_ids if str(faq_id).strip()
    ]

    if not clean_ids:

        return 0

    collection = get_collection("child")

    if collection.count() == 0:

        return 0

    deleted_count = 0

    for parent_faq_id in clean_ids:

        existing = collection.get(
            where={"parent_faq_id": parent_faq_id},
            include=[],
        )

        ids = (
            existing.get(
                "ids",
                [],
            )
            or []
        )

        if not ids:

            continue

        collection.delete(ids=ids)

        deleted_count += len(ids)

    return deleted_count


# ============================================================
# DELETE ALL DOCUMENTS FOR A PARENT
# ============================================================


def delete_parent_and_children(
    parent_faq_ids: list[str],
) -> dict:
    """
    Convenience operation for removing an entire FAQ from
    both Chroma collections.
    """

    removed_parents = delete_parent_documents(parent_faq_ids)

    removed_children = delete_child_documents(parent_faq_ids)

    return {
        "removed_parent_vectors": removed_parents,
        "removed_child_vectors": removed_children,
    }


# ============================================================
# COLLECTION COUNTS
# ============================================================


def get_collection_counts() -> dict:
    """
    Return current Chroma collection counts.

    Useful for:
        testing
        logging
        update verification
        stale-vector detection
    """

    parent_collection = get_collection("parent")

    child_collection = get_collection("child")

    return {
        "parents": (parent_collection.count()),
        "children": (child_collection.count()),
    }
