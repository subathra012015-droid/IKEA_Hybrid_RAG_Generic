from __future__ import annotations

import json
from pathlib import Path

from backend.a01_config.a01_3_config_loader import get_config


def save_snapshot(records: list[dict]) -> Path:
    cfg = get_config()
    path = Path(cfg.app.storage["snapshot_path"])
    path.parent.mkdir(parents=True, exist_ok=True)

    pretty = bool(cfg.ingestion.snapshot.get("pretty_json", True))

    with path.open("w", encoding="utf-8") as file:
        json.dump(
            records,
            file,
            ensure_ascii=False,
            indent=2 if pretty else None,
        )

    return path
