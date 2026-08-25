from __future__ import annotations

import logging

from backend.a02_ingestion.a02_1_website_loader import fetch_website
from backend.a02_ingestion.a02_2_faq_extractor import extract_faq_records
from backend.a02_ingestion.a02_3_snapshot_writer import save_snapshot
from backend.a02_ingestion.a02_4_faq_validator import validate_faq_records

logger = logging.getLogger(__name__)


def run_ingestion() -> list[dict]:
    html = fetch_website()
    extracted = extract_faq_records(html)
    validation = validate_faq_records(extracted)

    if not validation.valid_records:
        raise RuntimeError("No valid knowledge records were produced.")

    path = save_snapshot(validation.valid_records)

    logger.info(
        "Ingestion completed: extracted=%s valid=%s invalid=%s warnings=%s snapshot=%s",
        len(extracted),
        len(validation.valid_records),
        len(validation.invalid_records),
        len(validation.warning_records),
        path,
    )

    return validation.valid_records
