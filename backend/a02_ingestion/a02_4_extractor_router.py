from __future__ import annotations

import logging

from backend.a01_config.a01_3_config_loader import (
    get_config,
)

from backend.a02_ingestion.a02_2_generic_faq_extractor import (
    extract_generic_faq_records,
)

from backend.a02_ingestion.a02_3_ikea_faq_extractor import (
    extract_ikea_faq_records,
)

logger = logging.getLogger(__name__)


# ============================================================
# EXTRACTOR REGISTRY
# ============================================================


EXTRACTOR_REGISTRY = {
    "generic_faq": (extract_generic_faq_records),
    "ikea_faq": (extract_ikea_faq_records),
}


# ============================================================
# AVAILABLE EXTRACTORS
# ============================================================


def get_available_extractors() -> list[str]:
    """
    Return registered extractor names.

    Useful for:
        debugging
        validation
        future admin UI
    """

    return sorted(EXTRACTOR_REGISTRY.keys())


# ============================================================
# GET CONFIGURED EXTRACTOR
# ============================================================


def get_configured_extractor():
    """
    Resolve extractor from YAML.

    Example:

        extraction:
          extractor: generic_faq
    """

    config = get_config().ingestion.extraction

    extractor_name = (
        str(
            config.get(
                "extractor",
                "generic_faq",
            )
        )
        .strip()
        .lower()
    )

    extractor = EXTRACTOR_REGISTRY.get(extractor_name)

    if extractor is None:

        available = ", ".join(get_available_extractors())

        raise ValueError(
            f"Unknown extractor: "
            f"'{extractor_name}'. "
            f"Available extractors: "
            f"{available}"
        )

    return (
        extractor_name,
        extractor,
    )


# ============================================================
# EXTRACT
# ============================================================


def extract_records(
    html: str,
) -> list[dict]:
    """
    Route website HTML to configured extractor.
    """

    config = get_config()

    source = str(config.app.knowledge_source["url"]).strip()

    if not source:

        raise ValueError("Knowledge-source URL is missing.")

    (
        extractor_name,
        extractor,
    ) = get_configured_extractor()

    logger.info(
        "Selected extractor: %s",
        extractor_name,
    )

    records = extractor(
        html=html,
        source=source,
    )

    logger.info(
        "Extractor '%s' returned %s records.",
        extractor_name,
        len(records),
    )

    return records
