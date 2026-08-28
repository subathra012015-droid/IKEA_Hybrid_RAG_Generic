from __future__ import annotations

from dataclasses import (
    dataclass,
    field,
)

from backend.a01_config.a01_3_config_loader import (
    get_config,
)


@dataclass
class ValidationResult:
    valid_records: list[dict] = field(default_factory=list)

    invalid_records: list[dict] = field(default_factory=list)

    warning_records: list[dict] = field(default_factory=list)

    duplicate_ids: int = 0


def validate_faq_records(
    records: list[dict],
) -> ValidationResult:
    """
    Validate extracted FAQ records.

    Validation behavior comes from:

        config/validation.yaml
    """

    config = get_config().validation.faq_validation

    required_fields = set(
        config.get(
            "required_fields",
            [],
        )
    )

    minimum_question_length = int(
        config.get(
            "minimum_question_length",
            8,
        )
    )

    minimum_answer_length = int(
        config.get(
            "minimum_answer_length",
            2,
        )
    )

    warning_answer_length = int(
        config.get(
            "warning_answer_length",
            20,
        )
    )

    generic_questions = {
        str(question).strip().lower()
        for question in config.get(
            "generic_questions",
            [],
        )
    }

    duplicate_config = config.get(
        "duplicate_detection",
        {},
    )

    duplicate_detection_enabled = bool(
        duplicate_config.get(
            "enabled",
            True,
        )
    )

    duplicate_field = str(
        duplicate_config.get(
            "field",
            "faq_id",
        )
    )

    short_answer_behavior = (
        str(
            config.get(
                "short_answer",
                {},
            ).get(
                "behavior",
                "warning",
            )
        )
        .strip()
        .lower()
    )

    seen_values: set[str] = set()

    result = ValidationResult()

    for record in records:

        errors: list[str] = []

        warnings: list[str] = []

        # ====================================================
        # REQUIRED FIELDS
        # ====================================================

        missing_fields = [
            field_name
            for field_name in required_fields
            if not str(
                record.get(
                    field_name,
                    "",
                )
            ).strip()
        ]

        if missing_fields:

            errors.append("missing_fields:" + ",".join(missing_fields))

        question = str(
            record.get(
                "question",
                "",
            )
        ).strip()

        answer = str(
            record.get(
                "answer",
                "",
            )
        ).strip()

        # ====================================================
        # GENERIC QUESTION
        # ====================================================

        if question.lower() in generic_questions:

            errors.append("generic_question")

        # ====================================================
        # QUESTION LENGTH
        # ====================================================

        if len(question) < minimum_question_length:

            errors.append("question_too_short")

        # ====================================================
        # ANSWER LENGTH
        # ====================================================

        if len(answer) < minimum_answer_length:

            errors.append("answer_too_short")

        elif len(answer) < warning_answer_length:

            if short_answer_behavior == "error":

                errors.append("answer_too_short")

            elif short_answer_behavior == "warning":

                warnings.append("short_answer")

        # ====================================================
        # DUPLICATE DETECTION
        # ====================================================

        if duplicate_detection_enabled:

            duplicate_value = str(
                record.get(
                    duplicate_field,
                    "",
                )
            ).strip()

            if duplicate_value:

                if duplicate_value in seen_values:

                    result.duplicate_ids += 1

                    errors.append("duplicate_record")

                else:

                    seen_values.add(duplicate_value)

        # ====================================================
        # RESULT
        # ====================================================

        diagnostic_record = dict(record)

        diagnostic_record["errors"] = errors

        diagnostic_record["warnings"] = warnings

        if errors:

            result.invalid_records.append(diagnostic_record)

            continue

        result.valid_records.append(record)

        if warnings:

            result.warning_records.append(diagnostic_record)

    return result
