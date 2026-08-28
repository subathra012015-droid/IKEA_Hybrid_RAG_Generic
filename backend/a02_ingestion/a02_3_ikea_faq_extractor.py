from __future__ import annotations

import logging

logger = logging.getLogger(__name__)


def extract_ikea_faq_records(
    html: str,
    source: str,
) -> list[dict]:
    """
    Optional IKEA-specific extraction plugin.

    This plugin intentionally remains separate from the
    generic extractor.

    The current Generic project uses:

        extractor: generic_faq

    in config/ingestion.yaml.

    If IKEA-specific extraction is required later,
    the proven extraction logic from the original
    IKEA_Hybrid_RAG project can be inserted here
    without modifying the ingestion pipeline.

    Args:
        html:
            Raw website HTML.

        source:
            Knowledge-source URL.

    Returns:
        list[dict]:
            Extracted FAQ records.
    """

    raise NotImplementedError(
        "The IKEA-specific extractor is not enabled "
        "in the Generic project. "
        "Use extraction.extractor='generic_faq', "
        "or add the proven IKEA extraction logic here."
    )
