from __future__ import annotations

import logging
import time
import requests

from backend.a01_config.a01_3_config_loader import get_config

logger = logging.getLogger(__name__)


def fetch_website() -> str:
    cfg = get_config()
    url = cfg.app.knowledge_source["url"]
    request_cfg = cfg.ingestion.request

    headers = {
        "User-Agent": str(
            request_cfg.get("user_agent", "Generic-Hybrid-RAG/1.0")
        )
    }

    timeout = int(request_cfg.get("timeout_seconds", 30))
    retries = int(request_cfg.get("retries", 2))
    last_error = None

    for attempt in range(retries + 1):
        try:
            response = requests.get(
                url,
                headers=headers,
                timeout=timeout,
            )
            response.raise_for_status()
            logger.info("Website fetched successfully: %s", url)
            return response.text
        except requests.RequestException as error:
            last_error = error
            logger.warning(
                "Website fetch failed attempt %s/%s: %s",
                attempt + 1,
                retries + 1,
                error,
            )
            if attempt < retries:
                time.sleep(1 + attempt)

    raise RuntimeError(f"Unable to fetch knowledge source: {last_error}")
