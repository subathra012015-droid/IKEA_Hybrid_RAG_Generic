from __future__ import annotations

import hashlib
import json
import logging
import re
from bs4 import BeautifulSoup

from backend.a01_config.a01_3_config_loader import get_config

logger = logging.getLogger(__name__)


def _stable_id(question: str) -> str:
    return hashlib.sha256(question.strip().encode("utf-8")).hexdigest()[:16]


def _clean(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


def _extract_json_ld(soup: BeautifulSoup, source: str) -> list[dict]:
    records: list[dict] = []

    for script in soup.find_all("script", type="application/ld+json"):
        raw = script.string or script.get_text()
        if not raw.strip():
            continue

        try:
            payload = json.loads(raw)
        except Exception:
            continue

        nodes = payload if isinstance(payload, list) else [payload]
        work = list(nodes)

        while work:
            node = work.pop(0)
            if not isinstance(node, dict):
                continue

            graph = node.get("@graph")
            if isinstance(graph, list):
                work.extend(x for x in graph if isinstance(x, dict))

            if node.get("@type") != "FAQPage":
                continue

            for item in node.get("mainEntity", []):
                if not isinstance(item, dict):
                    continue

                question = _clean(item.get("name", ""))
                accepted = item.get("acceptedAnswer", {})
                answer = _clean(
                    accepted.get("text", "")
                    if isinstance(accepted, dict)
                    else ""
                )

                if question and answer:
                    records.append(
                        {
                            "faq_id": _stable_id(question),
                            "category": "FAQ",
                            "question": question,
                            "answer": answer,
                            "source": source,
                        }
                    )

    return records


def _extract_heuristic(soup: BeautifulSoup, source: str) -> list[dict]:
    blocks = []

    for tag in soup.find_all(
        ["h1", "h2", "h3", "h4", "button", "p", "div", "li"]
    ):
        text = _clean(tag.get_text(" ", strip=True))
        if text:
            blocks.append(text)

    compact = []
    for block in blocks:
        if not compact or compact[-1] != block:
            compact.append(block)

    question_re = re.compile(
        r"^(who|what|when|where|why|how|can|could|do|does|is|are|will|i |my ).*[?]$",
        re.IGNORECASE,
    )

    records = []

    for i, text in enumerate(compact):
        if len(text) < 8 or len(text) > 350:
            continue
        if not question_re.match(text):
            continue

        answer_parts = []
        for nxt in compact[i + 1 : i + 6]:
            if question_re.match(nxt):
                break
            if 2 <= len(nxt) <= 4000:
                answer_parts.append(nxt)
            if sum(len(x) for x in answer_parts) > 1800:
                break

        answer = _clean(" ".join(answer_parts))
        if answer:
            records.append(
                {
                    "faq_id": _stable_id(text),
                    "category": "General",
                    "question": text,
                    "answer": answer,
                    "source": source,
                }
            )

    return records


def extract_faq_records(html: str) -> list[dict]:
    cfg = get_config()
    source = cfg.app.knowledge_source["url"]
    soup = BeautifulSoup(html, "html.parser")

    records = []
    if cfg.ingestion.extraction.get("prefer_json_ld", True):
        records = _extract_json_ld(soup, source)

    if not records:
        records = _extract_heuristic(soup, source)

    unique = {record["faq_id"]: record for record in records}
    result = list(unique.values())

    logger.info("FAQ records extracted: %s", len(result))
    return result
