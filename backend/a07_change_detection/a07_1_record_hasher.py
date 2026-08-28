from __future__ import annotations

import hashlib
import json
import re

from copy import deepcopy

from backend.a01_config.a01_3_config_loader import (
    get_config,
)

# ============================================================
# CONFIGURATION
# ============================================================


def get_change_detection_config() -> dict:
    """
    Return the generic change-detection configuration.
    """

    return get_config().change_detection.change_detection


# ============================================================
# IDENTITY FIELD
# ============================================================


def get_identity_field() -> str:
    """
    Return the configured stable identity field.

    Examples:

        faq_id
        record_id
        product_id
        policy_id
        document_id
    """

    config = get_change_detection_config().get(
        "identity",
        {},
    )

    identity_field = str(
        config.get(
            "field",
            "record_id",
        )
    ).strip()

    if not identity_field:

        raise ValueError("Change-detection identity field " "cannot be empty.")

    return identity_field


# ============================================================
# NORMALIZE STRING
# ============================================================


def normalize_string(
    value: str,
) -> str:
    """
    Normalize strings before change comparison.

    Behavior is controlled through YAML.
    """

    config = (
        get_change_detection_config()
        .get(
            "comparison",
            {},
        )
        .get(
            "normalize",
            {},
        )
    )

    result = value

    if config.get(
        "trim_strings",
        True,
    ):

        result = result.strip()

    if config.get(
        "collapse_whitespace",
        True,
    ):

        result = re.sub(
            r"\s+",
            " ",
            result,
        )

    return result


# ============================================================
# RECURSIVE VALUE NORMALIZATION
# ============================================================


def normalize_value(
    value,
):
    """
    Normalize a value recursively.

    Supports:

        string
        number
        boolean
        list
        dictionary
        None

    This allows the change detector to work with
    more than FAQ records.
    """

    if isinstance(
        value,
        str,
    ):

        return normalize_string(value)

    if isinstance(
        value,
        list,
    ):

        return [normalize_value(item) for item in value]

    if isinstance(
        value,
        dict,
    ):

        return {
            str(key): normalize_value(item)
            for (
                key,
                item,
            ) in sorted(value.items())
        }

    return value


# ============================================================
# RECORD ID
# ============================================================


def get_record_id(
    record: dict,
) -> str:
    """
    Return stable identity for a source record.
    """

    identity_field = get_identity_field()

    raw_value = str(
        record.get(
            identity_field,
            "",
        )
    )

    record_id = normalize_string(raw_value)

    normalize_config = (
        get_change_detection_config()
        .get(
            "comparison",
            {},
        )
        .get(
            "normalize",
            {},
        )
    )

    if normalize_config.get(
        "lowercase_identity",
        False,
    ):

        record_id = record_id.lower()

    return record_id


# ============================================================
# COMPARABLE RECORD
# ============================================================


def build_comparable_record(
    record: dict,
) -> dict:
    """
    Create a canonical record used only for comparison.

    Configuration supports two modes:

    include_fields:
        compare only these fields

    include_fields: []
        compare all fields except ignore_fields
    """

    comparison_config = get_change_detection_config().get(
        "comparison",
        {},
    )

    include_fields = list(
        comparison_config.get(
            "include_fields",
            [],
        )
        or []
    )

    ignore_fields = set(
        comparison_config.get(
            "ignore_fields",
            [],
        )
        or []
    )

    source_record = deepcopy(record)

    if include_fields:

        comparable = {
            field_name: source_record.get(field_name)
            for field_name in include_fields
            if field_name not in ignore_fields
        }

    else:

        comparable = {
            key: value
            for (
                key,
                value,
            ) in source_record.items()
            if key not in ignore_fields
        }

    return normalize_value(comparable)


# ============================================================
# CANONICAL JSON
# ============================================================


def create_canonical_json(
    record: dict,
) -> str:
    """
    Serialize normalized content deterministically.

    sort_keys=True is critical.

    Same logical record
        -> same JSON representation
        -> same hash
    """

    comparable_record = build_comparable_record(record)

    return json.dumps(
        comparable_record,
        ensure_ascii=False,
        sort_keys=True,
        separators=(
            ",",
            ":",
        ),
    )


# ============================================================
# RECORD HASH
# ============================================================


def create_record_hash(
    record: dict,
) -> str:
    """
    Generate deterministic SHA256 content hash.
    """

    canonical_json = create_canonical_json(record)

    return hashlib.sha256(canonical_json.encode("utf-8")).hexdigest()


# ============================================================
# FIELD-LEVEL CHANGE DETECTION
# ============================================================


def determine_changed_fields(
    previous_record: dict,
    current_record: dict,
) -> list[str]:
    """
    Determine which comparable top-level fields changed.

    Useful for reports.

    Actual modified/unmodified determination is still
    based on canonical record hashes.
    """

    previous_comparable = build_comparable_record(previous_record)

    current_comparable = build_comparable_record(current_record)

    all_fields = sorted(
        set(previous_comparable.keys()) | set(current_comparable.keys())
    )

    changed_fields = []

    for field_name in all_fields:

        previous_value = previous_comparable.get(field_name)

        current_value = current_comparable.get(field_name)

        if previous_value != current_value:

            changed_fields.append(field_name)

    return changed_fields
