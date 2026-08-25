from __future__ import annotations

from functools import lru_cache
from langchain_openai import OpenAIEmbeddings

from backend.a01_config.a01_1_settings import settings


@lru_cache(maxsize=1)
def get_embedding_model() -> OpenAIEmbeddings:
    if not settings.openai_api_key:
        raise ValueError("OPENAI_API_KEY is missing.")

    return OpenAIEmbeddings(
        model=settings.openai_embedding_model,
        api_key=settings.openai_api_key,
    )
