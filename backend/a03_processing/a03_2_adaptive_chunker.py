from __future__ import annotations

import math
import re
from statistics import median

import numpy as np
from langchain_core.documents import Document

from backend.a01_config.a01_3_config_loader import get_config


def approx_tokens(text: str) -> int:
    return max(1, math.ceil(len(text) / 4))


def percentile(values: list[int], p: float) -> int:
    if not values:
        return 1
    return max(1, int(np.percentile(values, p)))


def derive_chunk_limits(documents: list[Document]) -> tuple[int, int, int]:
    cfg = get_config().processing.chunking
    adaptive = cfg["adaptive"]

    lengths = [approx_tokens(doc.page_content) for doc in documents]

    if adaptive.get("target_mode") == "corpus_percentile":
        target = percentile(
            lengths,
            float(adaptive.get("target_percentile", 75)),
        )
    else:
        target = int(
            adaptive.get("maximum_tokens", {}).get("fallback", 800)
        )

    min_cfg = adaptive.get("minimum_tokens", {})
    max_cfg = adaptive.get("maximum_tokens", {})

    min_tokens = (
        max(40, int(median(lengths) * 0.25))
        if min_cfg.get("mode") == "auto"
        else int(min_cfg.get("fallback", 120))
    )

    max_tokens = (
        max(target, percentile(lengths, 90))
        if max_cfg.get("mode") == "auto"
        else int(max_cfg.get("fallback", 800))
    )

    hard_max = int(adaptive.get("hard_maximum_tokens", 1200))
    max_tokens = min(max_tokens, hard_max)
    target = min(max(target, min_tokens), max_tokens)

    return min_tokens, target, max_tokens


def split_sentences(text: str) -> list[str]:
    pattern = get_config().processing.chunking.get(
        "sentence_split_regex",
        r"(?<=[.!?])\s+",
    )
    parts = [
        part.strip()
        for part in re.split(pattern, text)
        if part.strip()
    ]
    return parts or [text.strip()]


def _bag(sentence: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", sentence.lower()))


def boundary_similarity(a: str, b: str) -> float:
    A, B = _bag(a), _bag(b)
    if not A or not B:
        return 0.0
    return len(A & B) / len(A | B)


def adaptive_split(
    text: str,
    target_tokens: int,
    max_tokens: int,
) -> list[str]:
    paragraphs = [
        part.strip()
        for part in re.split(r"\n\s*\n", text)
        if part.strip()
    ]

    units = paragraphs if len(paragraphs) > 1 else split_sentences(text)

    threshold = float(
        get_config()
        .processing
        .chunking["semantic_split"]["similarity_threshold"]
        .get("fallback", 0.62)
    )

    chunks = []
    current = []

    for unit in units:
        if not current:
            current = [unit]
            continue

        current_text = "\n\n".join(current)
        candidate = "\n\n".join(current + [unit])

        current_tokens = approx_tokens(current_text)
        candidate_tokens = approx_tokens(candidate)
        cohesion = boundary_similarity(current[-1], unit)

        should_break = (
            candidate_tokens > max_tokens
            or (
                current_tokens >= target_tokens
                and cohesion < threshold
            )
        )

        if should_break:
            chunks.append(current_text.strip())
            current = [unit]
        else:
            current.append(unit)

    if current:
        chunks.append("\n\n".join(current).strip())

    return [chunk for chunk in chunks if chunk]


def create_child_documents(
    parent_documents: list[Document],
) -> list[Document]:
    _, target_tokens, max_tokens = derive_chunk_limits(parent_documents)

    children = []

    for parent in parent_documents:
        answer = parent.page_content.split("Answer:", 1)[-1].strip()
        answer_tokens = approx_tokens(answer)

        preserve_short = bool(
            get_config()
            .processing
            .chunking
            .get("preserve_complete_short_documents", True)
        )

        chunks = (
            [answer]
            if preserve_short and answer_tokens <= target_tokens
            else adaptive_split(
                answer,
                target_tokens=target_tokens,
                max_tokens=max_tokens,
            )
        )

        for index, chunk in enumerate(chunks):
            metadata = dict(parent.metadata)
            metadata.update(
                {
                    "document_type": "child",
                    "chunk_index": index,
                    "chunk_count": len(chunks),
                }
            )
            children.append(
                Document(
                    page_content=chunk,
                    metadata=metadata,
                )
            )

    return children
