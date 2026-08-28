from __future__ import annotations

import json
import logging

from pathlib import Path

from backend.a01_config.a01_3_config_loader import (
    get_config,
)

logger = logging.getLogger(__name__)


def save_snapshot(
    records: list[dict],
) -> Path:
    """
    Save validated knowledge records as JSON.

    The output path comes entirely from configuration.
    """

    config = get_config()

    snapshot_path = Path(config.app.storage["snapshot_path"])

    snapshot_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    pretty_json = bool(
        config.ingestion.snapshot.get(
            "pretty_json",
            True,
        )
    )

    with snapshot_path.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            records,
            file,
            ensure_ascii=False,
            indent=(2 if pretty_json else None),
        )

    logger.info(
        "Snapshot saved: %s",
        snapshot_path,
    )

    logger.info(
        "Snapshot records: %s",
        len(records),
    )

    return snapshot_path
