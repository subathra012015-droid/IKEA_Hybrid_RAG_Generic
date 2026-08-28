from __future__ import annotations

import logging

from dataclasses import dataclass


from backend.a02_ingestion.a02_1_website_loader import (
    fetch_website,
)

from backend.a02_ingestion.a02_4_extractor_router import (
    extract_records,
)

from backend.a02_ingestion.a02_6_faq_validator import (
    ValidationResult,
    validate_faq_records,
)

logger = logging.getLogger(__name__)


# ============================================================
# INGESTION RESULT
# ============================================================


@dataclass
class IngestionResult:
    """
    Complete ingestion output.

    Snapshot saving intentionally occurs later in the
    change-detection pipeline.
    """

    extracted_records: list[dict]

    validation: ValidationResult

    valid_records: list[dict]


# ============================================================
# INGESTION PIPELINE
# ============================================================


def run_ingestion() -> IngestionResult:
    """
    Fetch, extract and validate the configured knowledge source.

    IMPORTANT:

    This function does NOT overwrite the existing snapshot.

    Snapshot persistence happens only after change detection.
    """

    # ========================================================
    # STEP 1 - FETCH
    # ========================================================

    logger.info("Starting knowledge-source ingestion.")

    html = fetch_website()

    logger.info("Raw source content received.")

    # ========================================================
    # STEP 2 - EXTRACT
    # ========================================================

    extracted_records = extract_records(html)

    logger.info(
        "Records extracted: %s",
        len(extracted_records),
    )

    if not extracted_records:

        raise RuntimeError("The configured extractor " "did not return any records.")

    # ========================================================
    # STEP 3 - VALIDATE
    # ========================================================

    validation_result = validate_faq_records(extracted_records)

    logger.info(
        (
            "Validation completed: "
            "total=%s "
            "valid=%s "
            "invalid=%s "
            "warnings=%s "
            "duplicates=%s"
        ),
        len(extracted_records),
        len(validation_result.valid_records),
        len(validation_result.invalid_records),
        len(validation_result.warning_records),
        validation_result.duplicate_ids,
    )

    if not validation_result.valid_records:

        raise RuntimeError("No valid knowledge records " "were produced.")

    logger.info("Knowledge ingestion completed successfully.")

    return IngestionResult(
        extracted_records=(extracted_records),
        validation=(validation_result),
        valid_records=(validation_result.valid_records),
    )
