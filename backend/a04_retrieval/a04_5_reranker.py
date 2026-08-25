from __future__ import annotations

from pydantic import BaseModel, Field
from langchain_openai import ChatOpenAI

from backend.a01_config.a01_1_settings import settings
from backend.a01_config.a01_3_config_loader import (
    load_prompt,
)
from backend.a04_retrieval.a04_4_candidate_fusion import (
    FusedSearchResult,
)


class RankingItem(BaseModel):
    candidate_number: int
    score: float = Field(
        ge=0,
        le=1,
    )
    reason: str = ""


class RankingResponse(BaseModel):
    rankings: list[RankingItem]


def rerank_candidates(
    query: str,
    candidates: list[FusedSearchResult],
    top_k: int,
) -> list[FusedSearchResult]:
    if not candidates:
        return []

    if not settings.openai_api_key:
        return candidates[:top_k]

    model = ChatOpenAI(
        model=settings.openai_rerank_model,
        api_key=settings.openai_api_key,
        temperature=0,
    ).with_structured_output(
        RankingResponse
    )

    blocks = []

    for index, candidate in enumerate(
        candidates,
        start=1,
    ):
        doc = candidate.document

        blocks.append(
            f"CANDIDATE {index}\n"
            f"Question: {doc.metadata.get('question', '')}\n"
            f"Category: {doc.metadata.get('category', '')}\n"
            f"Content: {doc.page_content}\n"
        )

    prompt = (
        load_prompt("reranker.md")
        + "\n\nUSER QUERY:\n"
        + query
        + "\n\nCANDIDATES:\n"
        + "\n\n".join(blocks)
    )

    result = model.invoke(prompt)

    lookup = {
        index: candidate
        for index, candidate in enumerate(
            candidates,
            start=1,
        )
    }

    ranked = []
    seen = set()

    for item in sorted(
        result.rankings,
        key=lambda value: value.score,
        reverse=True,
    ):
        number = item.candidate_number

        if (
            number in lookup
            and number not in seen
        ):
            ranked.append(
                lookup[number]
            )
            seen.add(number)

    for number, candidate in lookup.items():
        if number not in seen:
            ranked.append(candidate)

    return ranked[:top_k]
