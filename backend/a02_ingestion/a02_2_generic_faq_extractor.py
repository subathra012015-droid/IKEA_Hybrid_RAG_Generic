from __future__ import annotations

import hashlib
import json
import logging
import re

from bs4 import BeautifulSoup

from backend.a01_config.a01_3_config_loader import (
    get_config,
)

logger = logging.getLogger(__name__)


# ============================================================
# TEXT HELPERS
# ============================================================


def clean_text(
    text: str,
) -> str:
    """
    Normalize extracted webpage text.
    """

    return re.sub(
        r"\s+",
        " ",
        text or "",
    ).strip()


def create_stable_id(
    question: str,
) -> str:
    """
    Create deterministic FAQ ID from question text.

    Same question
        -> same SHA256
        -> same FAQ ID

    This supports incremental change detection later.
    """

    normalized_question = clean_text(question).lower()

    return hashlib.sha256(normalized_question.encode("utf-8")).hexdigest()[:16]


# ============================================================
# JSON-LD EXTRACTION
# ============================================================


def extract_from_json_ld(
    soup: BeautifulSoup,
    source: str,
) -> list[dict]:
    """
    Extract schema.org FAQPage records.

    This is preferred because structured website data
    is usually cleaner than visible-page heuristics.
    """

    records: list[dict] = []

    scripts = soup.find_all(
        "script",
        type="application/ld+json",
    )

    for script in scripts:

        raw_content = script.string or script.get_text() or ""

        if not raw_content.strip():
            continue

        try:

            payload = json.loads(raw_content)

        except (
            json.JSONDecodeError,
            TypeError,
        ):

            continue

        nodes = (
            payload
            if isinstance(
                payload,
                list,
            )
            else [payload]
        )

        work_queue = list(nodes)

        while work_queue:

            node = work_queue.pop(0)

            if not isinstance(
                node,
                dict,
            ):
                continue

            # ------------------------------------------------
            # JSON-LD may contain @graph
            # ------------------------------------------------

            graph = node.get("@graph")

            if isinstance(
                graph,
                list,
            ):

                work_queue.extend(
                    item
                    for item in graph
                    if isinstance(
                        item,
                        dict,
                    )
                )

            # ------------------------------------------------
            # FAQPage
            # ------------------------------------------------

            node_type = node.get("@type")

            if node_type != "FAQPage":
                continue

            main_entities = node.get(
                "mainEntity",
                [],
            )

            if not isinstance(
                main_entities,
                list,
            ):
                continue

            for item in main_entities:

                if not isinstance(
                    item,
                    dict,
                ):
                    continue

                question = clean_text(
                    item.get(
                        "name",
                        "",
                    )
                )

                accepted_answer = item.get(
                    "acceptedAnswer",
                    {},
                )

                if isinstance(
                    accepted_answer,
                    dict,
                ):

                    answer = clean_text(
                        accepted_answer.get(
                            "text",
                            "",
                        )
                    )

                else:

                    answer = ""

                if not question:
                    continue

                if not answer:
                    continue

                records.append(
                    {
                        "faq_id": (create_stable_id(question)),
                        "category": "FAQ",
                        "question": question,
                        "answer": answer,
                        "source": source,
                        "extractor": ("generic_json_ld"),
                    }
                )

    return records


# ============================================================
# QUESTION DETECTION
# ============================================================


def looks_like_question(
    text: str,
) -> bool:
    """
    Determine whether visible text looks like
    a customer FAQ question.

    This deliberately uses structural language rules
    rather than domain-specific words.
    """

    config = get_config().ingestion.extraction

    minimum_length = int(
        config.get(
            "question_min_chars",
            8,
        )
    )

    maximum_length = int(
        config.get(
            "question_max_chars",
            350,
        )
    )

    if len(text) < minimum_length:
        return False

    if len(text) > maximum_length:
        return False

    # Strongest signal.
    if text.endswith("?"):
        return True

    # Some FAQ websites omit visible question marks.
    question_pattern = re.compile(
        (
            r"^(who|what|when|where|why|how|"
            r"can|could|would|should|"
            r"do|does|did|"
            r"is|are|was|were|"
            r"will|may|"
            r"i |my )"
        ),
        re.IGNORECASE,
    )

    return bool(question_pattern.search(text))


# ============================================================
# HTML HEURISTIC EXTRACTION
# ============================================================


def extract_visible_blocks(
    soup: BeautifulSoup,
) -> list[str]:
    """
    Extract useful visible text blocks.

    The implementation remains domain-neutral.
    """

    candidate_tags = [
        "h1",
        "h2",
        "h3",
        "h4",
        "h5",
        "button",
        "summary",
        "p",
        "li",
        "div",
    ]

    blocks: list[str] = []

    for tag in soup.find_all(candidate_tags):

        text = clean_text(
            tag.get_text(
                " ",
                strip=True,
            )
        )

        if not text:
            continue

        blocks.append(text)

    # ========================================================
    # REMOVE CONSECUTIVE DUPLICATES
    # ========================================================

    compact_blocks: list[str] = []

    for block in blocks:

        if not compact_blocks or compact_blocks[-1] != block:

            compact_blocks.append(block)

    return compact_blocks


def extract_from_visible_html(
    soup: BeautifulSoup,
    source: str,
) -> list[dict]:
    """
    Generic fallback FAQ extraction.

    Flow:

        visible blocks
            ↓
        detect question
            ↓
        collect following answer blocks
            ↓
        stop when next question begins
    """

    config = get_config().ingestion.extraction

    answer_min_chars = int(
        config.get(
            "answer_min_chars",
            2,
        )
    )

    answer_max_chars = int(
        config.get(
            "answer_max_chars",
            4000,
        )
    )

    maximum_answer_blocks = int(
        config.get(
            "maximum_answer_blocks",
            5,
        )
    )

    maximum_combined_chars = int(
        config.get(
            "maximum_combined_answer_chars",
            1800,
        )
    )

    blocks = extract_visible_blocks(soup)

    records: list[dict] = []

    for index, block in enumerate(blocks):

        question = clean_text(block)

        if not looks_like_question(question):
            continue

        answer_parts: list[str] = []

        following_blocks = blocks[index + 1 : index + 1 + maximum_answer_blocks]

        for next_block in following_blocks:

            cleaned_block = clean_text(next_block)

            # Next FAQ has started.
            if looks_like_question(cleaned_block):
                break

            if len(cleaned_block) < answer_min_chars:
                continue

            if len(cleaned_block) > answer_max_chars:
                continue

            answer_parts.append(cleaned_block)

            combined_length = sum(len(part) for part in answer_parts)

            if combined_length >= maximum_combined_chars:
                break

        answer = clean_text(" ".join(answer_parts))

        if not answer:
            continue

        records.append(
            {
                "faq_id": (create_stable_id(question)),
                "category": "General",
                "question": question,
                "answer": answer,
                "source": source,
                "extractor": ("generic_html"),
            }
        )

    return records


# ============================================================
# DEDUPLICATION
# ============================================================


def deduplicate_records(
    records: list[dict],
) -> list[dict]:
    """
    Deduplicate records using deterministic FAQ ID.
    """

    unique_records: dict[
        str,
        dict,
    ] = {}

    for record in records:

        faq_id = str(
            record.get(
                "faq_id",
                "",
            )
        ).strip()

        if not faq_id:
            continue

        existing = unique_records.get(faq_id)

        if existing is None:

            unique_records[faq_id] = record

            continue

        # Prefer the longer answer if the same
        # question was discovered multiple times.
        existing_answer = str(
            existing.get(
                "answer",
                "",
            )
        )

        new_answer = str(
            record.get(
                "answer",
                "",
            )
        )

        if len(new_answer) > len(existing_answer):

            unique_records[faq_id] = record

    return list(unique_records.values())


# ============================================================
# MAIN GENERIC EXTRACTOR
# ============================================================


def extract_generic_faq_records(
    html: str,
    source: str,
) -> list[dict]:
    """
    Generic FAQ extractor.

    Extraction order:

        1. JSON-LD FAQPage
        2. visible HTML fallback

    If structured records exist, they are preferred.

    The generic extractor contains no IKEA-specific
    vocabulary or selectors.
    """

    soup = BeautifulSoup(
        html,
        "html.parser",
    )

    config = get_config().ingestion.extraction

    prefer_json_ld = bool(
        config.get(
            "prefer_json_ld",
            True,
        )
    )

    records: list[dict] = []

    # ========================================================
    # STRUCTURED EXTRACTION
    # ========================================================

    if prefer_json_ld:

        structured_records = extract_from_json_ld(
            soup=soup,
            source=source,
        )

        if structured_records:

            records.extend(structured_records)

            logger.info(
                "Generic JSON-LD FAQs extracted: %s",
                len(structured_records),
            )

    # ========================================================
    # FALLBACK HTML EXTRACTION
    # ========================================================

    if not records:

        html_records = extract_from_visible_html(
            soup=soup,
            source=source,
        )

        records.extend(html_records)

        logger.info(
            "Generic HTML FAQs extracted: %s",
            len(html_records),
        )

    final_records = deduplicate_records(records)

    logger.info(
        "Generic FAQ extraction completed: %s",
        len(final_records),
    )

    return final_records
