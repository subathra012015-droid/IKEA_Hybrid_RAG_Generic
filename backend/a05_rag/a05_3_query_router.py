from __future__ import annotations

from dataclasses import dataclass

from backend.a01_config.a01_3_config_loader import (
    get_config,
)
from backend.a05_rag.a05_1_classification_schema import (
    QueryClassification,
)


@dataclass
class QueryRoute:
    strategy: str
    expand_parent: bool
    retrieve_multiple_targets: bool
    use_retrieval: bool


def route_query(
    classification: QueryClassification,
) -> QueryRoute:
    if not classification.requires_retrieval:
        return QueryRoute(
            strategy="none",
            expand_parent=False,
            retrieve_multiple_targets=False,
            use_retrieval=False,
        )

    metadata = (
        get_config()
        .intents
        .business_intents
        .get(
            classification.business_intent,
            {
                "retrieval_strategy":
                    "focused"
            },
        )
    )

    strategy = str(
        metadata.get(
            "retrieval_strategy",
            "focused",
        )
    )

    return QueryRoute(
        strategy=strategy,
        expand_parent=(
            strategy
            == "expand_parent"
        ),
        retrieve_multiple_targets=(
            strategy
            == "multi_target"
        ),
        use_retrieval=True,
    )
