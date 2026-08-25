from __future__ import annotations

from dataclasses import dataclass, field

from backend.a01_config.a01_3_config_loader import get_config


@dataclass
class ValidationResult:
    valid_records: list[dict] = field(default_factory=list)
    invalid_records: list[dict] = field(default_factory=list)
    warning_records: list[dict] = field(default_factory=list)
    duplicate_ids: int = 0


def validate_faq_records(records: list[dict]) -> ValidationResult:
    cfg = get_config().validation.faq_validation

    required = set(cfg.get("required_fields", []))
    min_q = int(cfg.get("minimum_question_length", 8))
    min_a = int(cfg.get("minimum_answer_length", 2))
    warn_a = int(cfg.get("warning_answer_length", 20))
    generic = {
        str(x).strip().lower()
        for x in cfg.get("generic_questions", [])
    }

    seen = set()
    result = ValidationResult()

    for record in records:
        errors = []
        warnings = []

        missing = [
            field
            for field in required
            if not str(record.get(field, "")).strip()
        ]
        if missing:
            errors.append(f"missing_fields:{','.join(missing)}")

        question = str(record.get("question", "")).strip()
        answer = str(record.get("answer", "")).strip()
        faq_id = str(record.get("faq_id", "")).strip()

        if question.lower() in generic:
            errors.append("generic_question")
        if len(question) < min_q:
            errors.append("question_too_short")
        if len(answer) < min_a:
            errors.append("answer_too_short")
        elif len(answer) < warn_a:
            warnings.append("short_answer")

        if faq_id in seen:
            result.duplicate_ids += 1
            errors.append("duplicate_id")
        seen.add(faq_id)

        enriched = dict(record)
        enriched["errors"] = errors
        enriched["warnings"] = warnings

        if errors:
            result.invalid_records.append(enriched)
        else:
            result.valid_records.append(record)
            if warnings:
                result.warning_records.append(enriched)

    return result
