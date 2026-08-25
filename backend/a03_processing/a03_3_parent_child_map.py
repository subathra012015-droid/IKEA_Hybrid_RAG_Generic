from __future__ import annotations

from collections import defaultdict
from langchain_core.documents import Document


def build_parent_child_map(
    parents: list[Document],
    children: list[Document],
) -> dict[str, list[Document]]:
    mapping: dict[str, list[Document]] = defaultdict(list)

    for child in children:
        mapping[str(child.metadata["parent_faq_id"])].append(child)

    for parent in parents:
        mapping.setdefault(str(parent.metadata["faq_id"]), [])

    return dict(mapping)
