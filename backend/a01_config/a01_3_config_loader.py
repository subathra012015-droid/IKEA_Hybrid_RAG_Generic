from __future__ import annotations

from functools import lru_cache

from pathlib import Path

import yaml


from backend.a01_config.a01_2_config_models import (
    AppConfig,
    IngestionConfig,
    ValidationConfig,
    ProcessingConfig,
    RetrievalConfig,
    PerformanceConfig,
    ConversationConfig,
    IntentConfig,
    GenerationConfig,
    LoggingConfig,
    ChangeDetectionConfig,
    ProjectConfig,
)

# ============================================================
# CONFIGURATION PATHS
# ============================================================


CONFIG_DIR = Path("config")


PROMPT_DIR = CONFIG_DIR / "prompts"


# ============================================================
# YAML LOADER
# ============================================================


def _load_yaml(
    name: str,
) -> dict:
    """
    Load one YAML configuration file.
    """

    path = CONFIG_DIR / name

    if not path.exists():

        raise FileNotFoundError(f"Configuration file not found: " f"{path}")

    with path.open(
        "r",
        encoding="utf-8",
    ) as file:

        return yaml.safe_load(file) or {}


# ============================================================
# PROJECT CONFIGURATION
# ============================================================


@lru_cache(maxsize=1)
def get_config() -> ProjectConfig:
    """
    Load and validate all project configuration once.

    The configuration object is cached so YAML files are
    not repeatedly opened for every operation.
    """

    return ProjectConfig(
        app=AppConfig(**_load_yaml("app.yaml")),
        ingestion=IngestionConfig(**_load_yaml("ingestion.yaml")),
        validation=ValidationConfig(**_load_yaml("validation.yaml")),
        processing=ProcessingConfig(**_load_yaml("processing.yaml")),
        retrieval=RetrievalConfig(**_load_yaml("retrieval.yaml")),
        performance=PerformanceConfig(**_load_yaml("performance.yaml")),
        conversation=ConversationConfig(**_load_yaml("conversation.yaml")),
        intents=IntentConfig(**_load_yaml("intents.yaml")),
        generation=GenerationConfig(**_load_yaml("generation.yaml")),
        logging=LoggingConfig(**_load_yaml("logging.yaml")),
        change_detection=ChangeDetectionConfig(**_load_yaml("change_detection.yaml")),
    )


# ============================================================
# PROMPT LOADER
# ============================================================


@lru_cache(maxsize=16)
def load_prompt(
    name: str,
) -> str:
    """
    Load Markdown prompt text.
    """

    path = PROMPT_DIR / name

    if not path.exists():

        raise FileNotFoundError(f"Prompt file not found: " f"{path}")

    return path.read_text(encoding="utf-8").strip()
