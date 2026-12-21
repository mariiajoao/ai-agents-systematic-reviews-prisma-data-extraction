from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional
from contextlib import contextmanager
import fcntl

from . import config
from .runtime_contract import normalise_alternatives, reconcile_failures


def _read_json(path: Path) -> Optional[Dict[str, Any]]:
    if not path.exists():
        return None
    try:
        with open(path, "r", encoding="utf-8") as fh:
            payload = json.load(fh)
            return payload if isinstance(payload, dict) else None
    except Exception:
        return None


@contextmanager
def _field_lock(field_dir: Path):
    """
    Serialize HTTP human overrides with the field pipeline process.
    """
    field_dir.mkdir(parents=True, exist_ok=True)
    output_dir = field_dir.parent.parent
    lock_root = output_dir.parent / ".locks"
    lock_root.mkdir(parents=True, exist_ok=True)
    lock_path = lock_root / f"{output_dir.name}__{field_dir.name}.field.lock"
    with open(lock_path, "a+", encoding="utf-8") as lock_file:
        fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)


@contextmanager
def _document_lock(agents_out_dir: Path):
    """
    Serialize document-level aggregate updates with the extraction pipeline.
    """
    agents_out_dir.mkdir(parents=True, exist_ok=True)
    lock_root = agents_out_dir.parent / ".locks"
    lock_root.mkdir(parents=True, exist_ok=True)
    lock_path = lock_root / f"{agents_out_dir.name}.document.lock"
    with open(lock_path, "a+", encoding="utf-8") as lock_file:
        fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)


def load_adjudication_fields(agents_out_dir: Path) -> List[Dict[str, Any]]:
    final = _read_json(agents_out_dir / "final_response.json")
    if final and final.get("final_fields"):
        return final["final_fields"]

    progress = _read_json(agents_out_dir / "task_3_adjudication_progress.json")
    if progress and progress.get("fields"):
        return progress["fields"]

    return []


def _build_field_dir_index(agents_out_dir: Path) -> Dict[str, Path]:
    """
    field_name -> its fields/<idx>_<slug>/ directory, read once per document.
    """
    fields_root = agents_out_dir / "fields"
    index: Dict[str, Path] = {}
    if not fields_root.is_dir():
        return index
    for sub in sorted(fields_root.iterdir()):
        data = _read_json(sub / "field_final.json")
        if data and data.get("field_name"):
            index[data["field_name"]] = sub
    return index

_SKIP_FILES = {"field_final.json", "task_3_adjudication.json", "task_3_adjudication_raw.json", "task_4_quality.json", "checkpoint_contract.json", "automated_original.json", "human_override.json"}


def _iter_attempt_files(field_dir: Path):
    for p in field_dir.glob("*.json"):
        if p.name in _SKIP_FILES or p.name.startswith("query_plan") or "evidence_packet" in p.name:
            continue
        yield p
    for sub_name in ("extractor_a", "extractor_b", "fallback"):
        sub = field_dir / sub_name
        if sub.is_dir():
            for p in sub.rglob("*.json"):
                if ".history" in p.relative_to(sub).parts:
                    continue
                if p.name.endswith("_context_failure.json") or p.name.endswith("_parse_error.json"):
                    continue
                yield p


def _label_for_attempt(path: Path) -> str:
    parent = path.parent.name
    name = path.stem
    if name.startswith("vlm"):
        return "VLM visual fallback"
    if parent == "fallback":
        agent = "A" if "_a_" in name else ("B" if "_b_" in name else "?")
        return f"Fallback strategy · Extractor {agent}"
    if parent in ("extractor_a", "extractor_b"):
        agent = "A" if parent == "extractor_a" else "B"
        if "materialized" in name:
            return f"Materialized retry · Extractor {agent}"
        if "evidence_batch" in name:
            tail = name.split("evidence_batch", 1)[-1]
            num = "".join(ch for ch in tail if ch.isdigit()) or "?"
            return f"Evidence batch {num} · Extractor {agent}"
        return f"Extractor {agent} · {name}"
    if name.startswith("task_2a"):
        return "Extractor A · primary pass"
    if name.startswith("task_2b"):
        return "Extractor B · primary pass"
    return name


def _coerce_confidence(value: Any) -> Optional[float]:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    return None


def _normalize_attempt(data: Dict[str, Any], field_name: str) -> Optional[Dict[str, Any]]:
    if isinstance(data.get("fields"), list):
        for item in data["fields"]:
            if item.get("field_name") == field_name:
                return {
                    "value": item.get("final_value"),
                    "verbatim": item.get("verbatim") or item.get("verbatim_excerpt"),
                    "evidence_excerpt": item.get("evidence_excerpt"),
                    "reasoning": item.get("reasoning"),
                    "confidence": _coerce_confidence(item.get("confidence")),
                    "completeness_confidence": _coerce_confidence(item.get("completeness_confidence")),
                    "needs_human_review": item.get("needs_human_review"),
                    "human_verified": item.get("human_verified"),
                    "location": item.get("location"),
                    "status": item.get("status"),
                    "extraction_mode": item.get("extraction_mode"),
                    "top_candidates": item.get("top_candidates") or [],
                    "candidate_discoveries": item.get("candidate_discoveries") or [],
                    "candidate_assessments": item.get("candidate_assessments") or [],
                }
        return None

    if data.get("field_name") not in (field_name, None):
        return None
    if "final_value" not in data and not (data.get("candidate_assessments") or data.get("top_candidates")):
        return None
    return {
        "value": data.get("final_value"),
        "verbatim": data.get("verbatim") or data.get("verbatim_excerpt"),
        "evidence_excerpt": data.get("evidence_excerpt"),
        "reasoning": data.get("reasoning"),
        "confidence": _coerce_confidence(data.get("confidence")),
        "completeness_confidence": _coerce_confidence(data.get("completeness_confidence")),
        "needs_human_review": data.get("needs_human_review"),
        "human_verified": data.get("human_verified"),
        "location": data.get("location"),
        "status": data.get("status"),
        "extraction_mode": data.get("extraction_mode"),
        "top_candidates": data.get("top_candidates") or [],
        "candidate_discoveries": data.get("candidate_discoveries") or [],
        "candidate_assessments": data.get("candidate_assessments") or [],
    }


def gather_extraction_attempts(field_dir: Optional[Path], field_name: str) -> List[Dict[str, Any]]:
    if field_dir is None:
        return []
    attempts: List[Dict[str, Any]] = []
    for path in _iter_attempt_files(field_dir):
        data = _read_json(path)
        if not data:
            continue
        norm = _normalize_attempt(data, field_name)
        if norm is None:
            continue
        norm["source"] = _label_for_attempt(path)
        attempts.append(norm)
    return attempts





def _coerce_human_override_value(field_def: Optional[Dict[str, Any]], raw_value: Any) -> Any:
    """
    Use the same executable schema constraints as automated extraction.
    """
    from agents.value_constraints import coerce_value, INVALID
    # An empty human entry explicitly leaves a field unresolved, rather than inventing a value merely to satisfy required=True.
    if raw_value is None or (isinstance(raw_value, str) and not raw_value.strip()):
        return None
    value = coerce_value(raw_value, (field_def or {}).get("validation_constraints") or {})
    if value is INVALID:
        raise ValueError("The human value does not satisfy the field type or validation constraints.")
    return value


def build_cell(adj_field: Optional[Dict[str, Any]], field_dir: Optional[Path]) -> Dict[str, Any]:
    if adj_field is None:
        return {
            "state": "pending",
            "status": "pending",
            "final_value": None,
            "confidence": None,
            "needs_human_review": False,
            "has_relevant_alternative": False,
            "recovered": False,
            "recovered_source": None,
            "human_verified": False,
        }
    final_value = adj_field.get("final_value")
    return {
        "state": "resolved" if final_value is not None else ("failed" if adj_field.get("status") == "failed" else "empty"),
        "status": adj_field.get("status"),
        "field_name": adj_field.get("field_name"),
        "final_value": final_value,
        "confidence": adj_field.get("confidence"),
        "completeness_confidence": adj_field.get("completeness_confidence"),
        "needs_human_review": bool(adj_field.get("needs_human_review")),
        "human_verified": bool(adj_field.get("human_verified")),
        "has_relevant_alternative": bool(adj_field.get("has_relevant_alternative")),
        "selected_source": adj_field.get("selected_source"),
        "verbatim": adj_field.get("verbatim"),
        "evidence_excerpt": adj_field.get("evidence_excerpt"),
        "chosen_evidence": adj_field.get("chosen_evidence"),
        "rationale": adj_field.get("rationale"),
        "selection_reasoning": adj_field.get("selection_reasoning"),
        "supporting_candidate_ranks": adj_field.get("supporting_candidate_ranks") or [],
        "supporting_evidence": adj_field.get("supporting_evidence") or [],
        "recovered": False,
        "recovered_source": None,
        "has_alternatives": bool(adj_field.get("alternatives")),
        "location": adj_field.get("location"),
    }


def build_table(schema_fields: List[Dict[str, Any]], documents: List[Dict[str, Any]], project_id: str, run_id: str) -> Dict[str, Any]:
    cells: Dict[str, Dict[str, Any]] = {}

    for doc in documents:
        doc_id = doc["id"]
        slug = doc["slug"]
        agents_out = config.document_agents_out_dir(project_id, run_id, slug)
        adj_fields = load_adjudication_fields(agents_out)
        by_name = {f.get("field_name"): f for f in adj_fields}
        field_dir_index = _build_field_dir_index(agents_out)

        row: Dict[str, Any] = {}
        for f in schema_fields:
            name = f["field_name"]
            row[name] = build_cell(by_name.get(name), field_dir_index.get(name))
        cells[doc_id] = row

    return {
        "fields": schema_fields,
        "documents": documents,
        "cells": cells,
    }


def _merge_candidate_assessments(candidates: List[Dict[str, Any]], assessments: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    by_rank = {int(a.get("rank")): a for a in assessments if isinstance(a, dict) and a.get("rank") is not None}
    merged: List[Dict[str, Any]] = []
    for candidate in candidates:
        if not isinstance(candidate, dict):
            continue
        item = dict(candidate)
        assessment = by_rank.get(int(candidate.get("rank", 0)))
        if assessment:
            item["relevant"] = assessment.get("relevant")
            item["assessment_value"] = assessment.get("candidate_value")
            item["assessment_reasoning"] = assessment.get("reasoning")
            item["evidence_excerpt"] = assessment.get("evidence_excerpt")
            item["assessment_verbatim"] = assessment.get("verbatim")
            item["assessment_location"] = assessment.get("location")
        item["option_value"] = item.get("value") if item.get("value") is not None else item.get("assessment_value")
        item["option_reasoning"] = item.get("reasoning") or item.get("assessment_reasoning")
        merged.append(item)
    return merged


def _build_all_field_options(extractor_a: Optional[Dict[str, Any]], extractor_b: Optional[Dict[str, Any]], attempts: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    options: List[Dict[str, Any]] = []
    seen = set()

    def add(source: str, kind: str, candidate: Dict[str, Any], attempt: Optional[Dict[str, Any]] = None):
        value = candidate.get("value") if candidate.get("value") is not None else (candidate.get("candidate_value") if candidate.get("candidate_value") is not None else candidate.get("option_value"))
        verbatim = candidate.get("verbatim") or candidate.get("evidence_excerpt") or ""
        key = (source, json.dumps(value, ensure_ascii=False, sort_keys=True, default=str), str(verbatim), candidate.get("rank"))
        if key in seen:
            return
        seen.add(key)
        item = dict(candidate)
        item.update({
            "source": source,
            "kind": kind,
            "option_value": value,
            "option_reasoning": candidate.get("reasoning") or candidate.get("assessment_reasoning") or (attempt or {}).get("reasoning"),
        })
        if attempt:
            item["attempt_value"] = attempt.get("value")
            item["attempt_confidence"] = attempt.get("confidence")
            item["attempt_location"] = attempt.get("location")
            item["attempt_needs_human_review"] = attempt.get("needs_human_review")
            item["attempt_extraction_mode"] = attempt.get("extraction_mode")
        options.append(item)

    # Primary source: each extractor's own merged result, aggregated across ALL of its evidence batches
    # (task_2a_extractor_a.json / task_2b_extractor_b.json).
    # Since the pipeline fix that backfills candidate_assessments from the raw evidence-batch outputs,
    # this is the one place that reliably carries the per-evidence extracted value
    # (candidate_value) together with its own relevance/reasoning,
    # already de-duplicated by rank across batch 1 + batch 2.
    # Prefer this over the raw per-batch attempt files below,
    # which would otherwise show the same candidates twice (once per batch) and,
    # for the materialized/fallback attempts specifically,
    # can carry a self-reported confidence of 0 that doesn't reflect how well-grounded the option actually is.
    for label, extractor in (("Extractor A", extractor_a), ("Extractor B", extractor_b)):
        if not extractor:
            continue
        candidates = _merge_candidate_assessments(
            extractor.get("top_candidates") or [],
            extractor.get("candidate_assessments") or [],
        )
        for candidate in candidates:
            add(label, "extractor_option", candidate)

    for attempt in attempts:
        source = attempt.get("source") or "Fallback / retry"
        source_lower = source.lower()
        if "evidence batch" in source_lower or "primary pass" in source_lower:
            # Already covered above via extractor_a/extractor_b, which merge and de-duplicate across all of that extractor's batches.
            continue
        candidates = _merge_candidate_assessments(
            attempt.get("top_candidates") or [],
            attempt.get("candidate_assessments") or [],
        )
        if candidates:
            for candidate in candidates:
                add(source, "fallback_option", candidate, attempt)
        elif attempt.get("value") is not None:
            add(source, "fallback_result", {
                "rank": 1,
                "value": attempt.get("value"),
                "verbatim": attempt.get("verbatim") or "",
                "evidence_excerpt": attempt.get("evidence_excerpt"),
                "location": attempt.get("location"),
                "confidence": attempt.get("confidence"),
                "reasoning": attempt.get("reasoning") or "",
                "needs_human_review": attempt.get("needs_human_review"),
            }, attempt)

    return options


def load_field_detail(project_id: str, run_id: str, slug: str, field_name: str) -> Dict[str, Any]:
    agents_out = config.document_agents_out_dir(project_id, run_id, slug)

    adj_fields = load_adjudication_fields(agents_out)
    adjudicated = next((f for f in adj_fields if f.get("field_name") == field_name), None)

    field_dir = _build_field_dir_index(agents_out).get(field_name)

    detail: Dict[str, Any] = {
        "field_name": field_name,
        "adjudicated": adjudicated,
        "extractor_a": None,
        "extractor_b": None,
        "quality": None,
        "recovery": None,
        "other_attempts": [],
        "chosen_evidence": (
            [(adjudicated or {}).get("chosen_evidence")]
            if isinstance((adjudicated or {}).get("chosen_evidence"), dict)
            else ((adjudicated or {}).get("chosen_evidence") or [])
        ),
        "alternatives": normalise_alternatives((adjudicated or {}).get("alternatives")),
        "supporting_evidence": (adjudicated or {}).get("supporting_evidence") or [],
    }

    detail["recovery"] = None

    if field_dir:
        a = _read_json(field_dir / "task_2a_extractor_a.json")
        b = _read_json(field_dir / "task_2b_extractor_b.json")
        quality = _read_json(field_dir / "task_4_quality.json")

        def _first_field(payload):
            if payload and payload.get("fields"):
                return payload["fields"][0]
            return None

        detail["extractor_a"] = _first_field(a)
        detail["extractor_b"] = _first_field(b)
        detail["quality"] = quality

        all_attempts = gather_extraction_attempts(field_dir, field_name)
        with_values = [a for a in all_attempts if a.get("value") is not None]
        with_values.sort(key=lambda a: (a.get("confidence") if a.get("confidence") is not None else -1), reverse=True)
        detail["other_attempts"] = with_values
        all_option_attempts = [
            attempt for attempt in all_attempts
            if "evidence batch 1" not in str(attempt.get("source", "")).lower()
        ]
        detail["all_options"] = _build_all_field_options(
            detail["extractor_a"], detail["extractor_b"], all_option_attempts
        )

        for alternative in normalise_alternatives((adjudicated or {}).get("alternatives")):
            if not isinstance(alternative, dict):
                continue
            detail["all_options"].append({
                **alternative,
                "source": alternative.get("source") or "Adjudication alternative",
                "kind": "final_alternative",
                "option_value": alternative.get("value") if alternative.get("value") is not None else alternative.get("final_value"),
                "option_reasoning": alternative.get("reasoning") or alternative.get("rationale"),
            })
    else:
        detail["all_options"] = []

    return detail


def run_progress(schema_fields: List[Dict[str, Any]], project_id: str, run_id: str, slug: str) -> Dict[str, Any]:
    agents_out = config.document_agents_out_dir(project_id, run_id, slug)
    completed_path = agents_out / "completed_fields.json"
    data = _read_json(completed_path)
    completed = data.get("completed_fields", []) if data else []
    return {
        "completed_fields": completed,
        "total_fields": len(schema_fields),
    }



def apply_human_override(agents_out_dir: Path, field_name: str, payload: Dict[str, Any], field_def: Optional[Dict[str, Any]] = None, context_contract: Optional[str] = None) -> Dict[str, Any]:
    field_dir = _build_field_dir_index(agents_out_dir).get(field_name)
    if field_dir is None:
        raise FileNotFoundError(f"Field output not found: {field_name}")
    with _document_lock(agents_out_dir):

        # Use the same lock ordering as the pipeline (document -> field) for operations that need both locks.
        with _field_lock(field_dir):
            return _apply_human_override_unlocked(
                agents_out_dir, field_name, payload, field_def=field_def, context_contract=context_contract
            )


def _apply_human_override_unlocked(agents_out_dir: Path, field_name: str, payload: Dict[str, Any], field_def: Optional[Dict[str, Any]] = None, context_contract: Optional[str] = None) -> Dict[str, Any]:
    """
    Persist a human correction without deleting the original extraction trace.
    """
    final_path = agents_out_dir / "final_response.json"
    extraction_path = agents_out_dir / "extraction.json"
    task3_path = agents_out_dir / "task_3_adjudication.json"
    task3_progress_path = agents_out_dir / "task_3_adjudication_progress.json"
    task5_path = agents_out_dir / "task_5_final.json"
    completed_fields_path = agents_out_dir / "completed_fields.json"
    field_failures_path = agents_out_dir / "field_failures.json"
    field_dir = _build_field_dir_index(agents_out_dir).get(field_name)
    if field_dir is None:
        raise FileNotFoundError(f"Field output not found: {field_name}")

    field_path = field_dir / "field_final.json"
    current = _read_json(field_path)
    if not current:
        raise FileNotFoundError(f"Field final output not found: {field_name}")
    if not str(payload.get("rationale") or "").strip():
        raise ValueError("A human override requires a rationale.")

    corrected_value = _coerce_human_override_value(field_def, payload.get("final_value"))
    original_path = field_dir / "automated_original.json"
    original = _read_json(original_path) or current
    override = {
        "human_context_contract": context_contract,
        "field_name": field_name,
        "original_value": original.get("final_value"),
        "previous_value": current.get("final_value"),
        "original_status": original.get("status"),
        "original_source": original.get("selected_source"),
        "corrected_value": corrected_value,
        "rationale": str(payload.get("rationale") or "").strip(),
        "evidence_excerpt": payload.get("evidence_excerpt"),
        "location": payload.get("location"),
        "automated_confidence": original.get("confidence"),
        "automated_completeness_confidence": original.get("completeness_confidence"),
        "timestamp_utc": __import__("datetime").datetime.now(__import__("datetime").timezone.utc).isoformat(),
    }
    def _write_json(path: Path, data: Dict[str, Any]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp")
        payload = json.dumps(data, indent=2, ensure_ascii=False)
        with open(tmp, "w", encoding="utf-8") as fh:
            fh.write(payload)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    if not original_path.exists():
        _write_json(original_path, current)
    corrected_evidence = str(payload.get("evidence_excerpt") or "").strip() or None
    supplied_location = payload.get("location")

    # The UI pre-populates the previous exact evidence excerpt when the reviewer opens an override form.
    # If the reviewer leaves that evidence unchanged, preserving its existing location is safe and avoids silently destroying provenance.
    # A genuinely new human-supplied excerpt still requires an explicit location;
    # never guess or inherit a location for changed evidence.
    previous_evidence = str(current.get("evidence_excerpt") or "").strip() or None
    previous_verbatim = str(current.get("verbatim") or "").strip() or None
    evidence_is_unchanged = bool(
        corrected_evidence
        and previous_evidence
        and corrected_evidence == previous_evidence
    ) or bool(
        corrected_evidence
        and previous_verbatim
        and corrected_evidence == previous_verbatim
    )
    corrected_location = supplied_location if supplied_location else (current.get("location") if evidence_is_unchanged else None)
    if corrected_location and corrected_location.get("page") is not None:
        page = corrected_location["page"]
        if isinstance(page, bool) or not isinstance(page, int) or page < 1:
            raise ValueError("Evidence page must be a positive integer.")
    if corrected_evidence and not evidence_is_unchanged and not (corrected_location and (corrected_location.get("page") is not None or corrected_location.get("source_file"))):
        raise ValueError("New supporting evidence requires a page or source-file location.")

    current["final_value"] = corrected_value
    current["selected_source"] = "HUMAN"
    has_corrected_value = corrected_value is not None
    verified_absence = bool(payload.get("verified_absence")) and not has_corrected_value
    resolution_passed = has_corrected_value or verified_absence
    current["status"] = "found" if has_corrected_value else "not_reported" if verified_absence else "not_found"
    current["needs_human_review"] = False
    current["rationale"] = str(payload.get("rationale") or "Human reviewer override.").strip()
    current["selection_reasoning"] = "Human reviewer replaced the automated result; the original result is preserved in automated_original.json."
    current["human_override"] = None
    current["human_verified"] = True
    current["human_context_contract"] = context_contract
    current["review_reasons"] = []
    current["answer_validation"] = {"evaluated_value": corrected_value, "validation_source": "human", "previous_automated_validation": original.get("answer_validation") or {}}
    current["has_relevant_alternative"] = False
    current["evidence_excerpt"] = corrected_evidence
    current["verbatim"] = corrected_evidence
    current["location"] = corrected_location
    current["chosen_evidence"] = None
    current["supporting_candidate_ranks"] = []
    current["supporting_evidence"] = []
    current["confidence"] = None
    current["completeness_confidence"] = None
    current["human_verified"] = True
    current["confidence_breakdown"] = {}
    current["absence_proof"] = {"verified_by": "human", "verified_absence": True, "human_context_contract": context_contract} if verified_absence else {}
    current["fallback_decision"] = {"triggered": False, "overridden_by_human": True}
    current["validation_mode"] = "human_override"

    if corrected_value is not None and corrected_evidence:
        current["chosen_evidence"] = {
            "rank": 0,
            "field_name": field_name,
            "value": corrected_value,
            "verbatim": corrected_evidence,
            "evidence_excerpt": corrected_evidence,
            "location": corrected_location or {},
            "score": 0.0,
            "confidence": None,
            "retrieval_origin": "human_override",
            "reasoning": current["rationale"],
        }

    snapshot = dict(current)
    snapshot["human_override"] = {k: v for k, v in override.items()}
    override["field_snapshot"] = snapshot
    current["human_override"] = {k: v for k, v in override.items() if k != "field_snapshot"}
    event_name = override["timestamp_utc"].replace(":", "-") + ".json"
    _write_json(field_dir / "human_overrides" / event_name, override)
    _write_json(field_dir / "human_override.json", override)
    _write_json(field_path, current)

    def update_field_list(data: Dict[str, Any]) -> None:
        # task_3 files use "fields", while task_5/final/extraction use "final_fields".
        # Update whichever container this artifact actually contains;
        # never silently skip the adjudication progress artifacts.
        fields = data.get("final_fields")
        if not isinstance(fields, list):
            fields = data.get("fields")
        if not isinstance(fields, list):
            return
        for item in fields:
            if isinstance(item, dict) and item.get("field_name") == field_name:
                for key in ("final_value", "status", "selected_source", "needs_human_review", "rationale", "selection_reasoning", "evidence_excerpt", "verbatim", "location", "confidence", "completeness_confidence", "fallback_decision", "chosen_evidence", "supporting_candidate_ranks", "supporting_evidence", "confidence_breakdown", "human_verified", "validation_mode", "absence_proof", "review_reasons", "answer_validation", "has_relevant_alternative", "human_context_contract"):
                    if key in current:
                        item[key] = current[key]
                item["human_override"] = override
                break

    for path in (task3_path, task3_progress_path, task5_path, final_path, extraction_path):
        data = _read_json(path)
        if not data:
            continue
        update_field_list(data)
        reconcile_failures(data, field_name)
        if isinstance(data.get("completed_fields"), list) and field_name not in data["completed_fields"]:
            data["completed_fields"].append(field_name)

        if path.name in {"task_5_final.json", "final_response.json", "extraction.json"}:
            metadata = data.setdefault("metadata", {})
            history = metadata.setdefault("human_overrides", [])
            history.append({k: v for k, v in override.items() if k != "field_snapshot"})
        _write_json(path, data)

    field_qa_path = field_dir / "task_4_quality.json"
    field_qa = _read_json(field_qa_path)
    if isinstance(field_qa, dict) and isinstance(field_qa.get("checks"), list):
        for check in field_qa["checks"]:
            if isinstance(check, dict) and check.get("field_name") == field_name:
                check["passed"] = bool(resolution_passed)
                check["issues"] = [] if resolution_passed else ["Human override explicitly left the field unresolved."]
                check["corrected_needs_human_review"] = False
        field_qa["overall_passed"] = all(bool(c.get("passed")) for c in field_qa["checks"] if isinstance(c, dict))
        _write_json(field_qa_path, field_qa)

    for path in (agents_out_dir / "task_4_quality.json", agents_out_dir / "task_4_quality_progress.json"):
        data = _read_json(path)
        if not data or not isinstance(data.get("checks"), list):
            continue
        for check in data["checks"]:
            if isinstance(check, dict) and check.get("field_name") == field_name:
                if resolution_passed:
                    check["passed"] = True
                    check["issues"] = []
                    check["corrected_needs_human_review"] = False
                else:
                    check["passed"] = False
                    check["issues"] = ["Human override explicitly left the field unresolved."]
                    check["corrected_needs_human_review"] = False
        data["overall_passed"] = all(bool(c.get("passed")) for c in data["checks"] if isinstance(c, dict))
        _write_json(path, data)

    completed_data = _read_json(completed_fields_path) or {"completed_fields": []}
    completed = completed_data.get("completed_fields")
    if not isinstance(completed, list):
        completed = []
    if field_name not in completed:
        completed.append(field_name)
    completed_data["completed_fields"] = completed
    _write_json(completed_fields_path, completed_data)

    failure_data = _read_json(field_failures_path)
    if isinstance(failure_data, dict):
        reconcile_failures(failure_data, field_name)
        _write_json(field_failures_path, failure_data)

    updated_qa = _read_json(agents_out_dir / "task_4_quality.json")
    if isinstance(updated_qa, dict):
        updated_quality_status = "passed" if bool(updated_qa.get("overall_passed")) else "failed"
        for path in (task5_path, final_path, extraction_path):
            data = _read_json(path)
            if not data:
                continue
            data["quality_gate"] = updated_qa
            data["quality_status"] = updated_quality_status
            _write_json(path, data)

    return current
