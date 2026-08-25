from __future__ import annotations

import json
from pathlib import Path

from backend.a01_config.a01_3_config_loader import (
    get_config,
)


def load_snapshot() -> list[dict]:
    path = Path(
        get_config()
        .app
        .storage[
            "snapshot_path"
        ]
    )

    if not path.exists():
        raise FileNotFoundError(
            (
                f"Snapshot not found: {path}. "
                "Run python update_knowledge.py first."
            )
        )

    with path.open(
        "r",
        encoding="utf-8",
    ) as file:
        data = json.load(file)

    if not isinstance(
        data,
        list,
    ):
        raise ValueError(
            "Snapshot must contain "
            "a JSON list of records."
        )

    return data
