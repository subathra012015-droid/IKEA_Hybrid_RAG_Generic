"""
Application logging configuration.

Purpose
-------
Keep useful project logs visible while suppressing noisy logs from
third-party libraries such as HTTP clients and Hugging Face.

This keeps the terminal readable for end users while still allowing
our own application logs to be shown.
"""

import logging


def configure_logging() -> None:
    """
    Configure application-wide logging.

    Project logs remain visible at INFO level.
    Third-party infrastructure logs are reduced to WARNING level.
    """

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )

    # ------------------------------------------------------------
    # Suppress noisy HTTP client logs.
    #
    # These libraries normally print every HTTP request such as:
    # GET / HEAD / POST requests to Hugging Face and OpenAI.
    # ------------------------------------------------------------
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)

    # Some parts of the application/library stack may use this alias.
    logging.getLogger("httpx2").setLevel(logging.WARNING)

    # ------------------------------------------------------------
    # Suppress verbose Hugging Face/model-loading logs.
    #
    # Actual warnings and errors will still be shown.
    # ------------------------------------------------------------
    logging.getLogger("huggingface_hub").setLevel(logging.WARNING)
    logging.getLogger("sentence_transformers").setLevel(logging.WARNING)
    logging.getLogger("transformers").setLevel(logging.WARNING)

    # ------------------------------------------------------------
    # Keep our own project logs at INFO.
    # ------------------------------------------------------------
    logging.getLogger("backend").setLevel(logging.INFO)
