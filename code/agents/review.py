"""
One final review policy applied after all value/provenance repairs.
"""

from __future__ import annotations

import math
import os
from typing import Any

from .models import AnswerValidation


def normalize_assessment(raw: Any) -> dict:
    try:
        return AnswerValidation.model_validate(raw, strict=True).model_dump(mode="json")
    except (ValueError, TypeError):
        return AnswerValidation(issues=["Semantic assessment was missing or malformed."]).model_dump(mode="json")


def _threshold(name: str, default: float) -> float:
    try:
        value = float(os.environ.get(name, str(default)))
    except (ValueError, TypeError):
        return default
    return value if math.isfinite(value) and 0 <= value <= 1 else default


def review_policy() -> dict[str, float]:
    return {"confidence_threshold": _threshold("FINAL_HUMAN_REVIEW_CONFIDENCE_THRESHOLD", .65),
            "completeness_threshold": _threshold("FINAL_COMPLETENESS_HUMAN_REVIEW_THRESHOLD", .80)}


def source_requires_verification(field: Any) -> bool:
    evidence = list(field.supporting_evidence)
    if field.chosen_evidence is not None:
        evidence.append(field.chosen_evidence)
    for item in evidence:
        flags = item.source_flags
        suspect = (flags.get("needs_vlm") or flags.get("transcription_suspect") or flags.get("mixed_columns")
                   or ("structure_verified" in flags and flags["structure_verified"] in (False, 0)))
        if suspect and not (flags.get("visual_verification") or {}).get("confirmed"):
            return True
    return False


def final_review(field: Any, *, policy: dict | None = None, quality_issues: list[str] | None = None) -> Any:
    """
    Do not inherit flags from obsolete intermediate attempts.
    """
    policy = policy or review_policy()
    provenance_complete = bool(field.verbatim and field.evidence_excerpt and field.location
                               and field.location.page is not None and field.chosen_evidence)
    reasons = []
    if field.human_verified:
        if field.final_value is None and field.status != "not_reported":
            reasons.append("human_marked_unresolved")
    else:
        assessment = normalize_assessment(field.answer_validation)
        if field.final_value is None:
            reasons.append("verified_absence" if field.status == "not_reported" else "missing_value")
        if field.final_value is not None and not provenance_complete:
            reasons.append("incomplete_provenance")
        if field.final_value is not None and source_requires_verification(field):
            reasons.append("unverified_source_transcription")
        if field.selected_source in {"none", "VLM"} or field.status in {"failed", "ambiguous", "inferred", "low_relevance"}:
            reasons.append("unresolved_or_visual_only")
        if field.final_value is not None:
            if field.confidence is None or not math.isfinite(field.confidence) or field.confidence < policy["confidence_threshold"]:
                reasons.append("low_evidence_confidence")
            if field.completeness_confidence is None:
                reasons.append("unknown_completeness")
            elif not math.isfinite(field.completeness_confidence) or field.completeness_confidence < policy["completeness_threshold"]:
                reasons.append("incomplete_answer")
            for name, reason in (("field_fit", "unverified_field_fit"), ("scope_fit", "unverified_scope_fit"),
                                 ("value_supported", "unverified_value_support"), ("coverage_complete", "unverified_coverage")):
                if assessment.get(name) is not True:
                    reasons.append(reason)
            if not assessment.get("assessment_target"):
                reasons.append("unbound_semantic_assessment")
        if assessment.get("issues") or assessment.get("unresolved_conflict"):
            reasons.append("suspect_or_conflicting_answer")
        if os.environ.get("FINAL_FALLBACK_HUMAN_REVIEW", "0").casefold() in {"1", "true", "yes"} and field.selected_source.startswith("fallback_"):
            reasons.append("explicit_fallback_review_policy")
    if quality_issues:
        reasons.append("quality_gate_issues")
    return field.model_copy(update={"needs_human_review": bool(reasons), "review_reasons": list(dict.fromkeys(reasons)),
                                    "review_policy": policy, "provenance_complete": provenance_complete})
