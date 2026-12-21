"""
Small, dependency-free contracts shared by exports, imports and the API.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

ACTIVE_DOCUMENT_STATES = {"queued", "ingesting", "rag_indexing", "extracting"}
INTERNAL_DIRECTORIES = {".locks", ".history", ".failed", "__pycache__"}


def is_exportable(path: Path, root: Path) -> bool:
    relative = path.relative_to(root)
    return not any(part in INTERNAL_DIRECTORIES or (part.startswith(".") and ".staging_" in part)
                   for part in relative.parts) and not path.name.endswith((".tmp", ".lock"))


def read_tail(path: Path, max_bytes: int = 20000) -> str:
    try:
        with path.open("rb") as stream:
            stream.seek(0, 2)
            stream.seek(max(0, stream.tell() - max_bytes))
            return stream.read(max_bytes).decode("utf-8", errors="replace")
    except OSError:
        return ""


def extraction_completion(payload: Any, expected_names: list[str]) -> tuple[bool, str]:
    """
    Execution completeness is independent of scientific quality/review status.
    """
    if not isinstance(payload, dict):
        return False, "Invalid extraction JSON."
    metadata = payload.get("metadata") if isinstance(payload.get("metadata"), dict) else {}
    failures = payload.get("failed_fields") or metadata.get("failed_fields") or []
    fields = payload.get("final_fields")
    if not isinstance(fields, list):
        return False, "Extraction has no final_fields list."
    if any(not isinstance(field, dict) or not isinstance(field.get("field_name"), str) for field in fields):
        return False, "Invalid extraction field entry."
    by_name = {field["field_name"]: field for field in fields}
    if len(by_name) != len(fields):
        return False, "Duplicate extraction field entries."
    statuses = {"found", "not_found", "ambiguous", "low_relevance", "not_reported", "failed", "inferred"}
    incoherent = [name for name, field in by_name.items()
                  if field.get("status") not in statuses
                  or (field.get("status") in {"found", "inferred"} and field.get("final_value") is None)
                  or (field.get("status") in {"not_found", "not_reported", "failed"} and field.get("final_value") is not None)]
    if incoherent:
        return False, f"Inconsistent extraction field states: {incoherent}."
    missing = [name for name in expected_names if name not in by_name]
    failed = [name for name, field in by_name.items() if field.get("status") == "failed"]
    if failures or failed or missing:
        return False, f"Incomplete extraction: missing={missing}; failed={failed or failures}."
    if payload.get("execution_status") not in {None, "completed", "resolved_by_human"}:
        return False, f"Extraction execution state: {payload.get('execution_status')}."
    return True, ""


def reconcile_failures(payload: dict, field_name: str) -> None:
    """
    Remove a resolved failure while retaining its audit history.
    """
    for container in (payload, payload.get("metadata")):
        if not isinstance(container, dict):
            continue
        failures = container.get("failed_fields")
        if isinstance(failures, list):
            resolved = [item for item in failures if isinstance(item, dict) and item.get("field_name") == field_name]
            container["failed_fields"] = [item for item in failures if item not in resolved]
            if resolved:
                container.setdefault("resolved_execution_failures", []).extend(resolved)
        if container.get("execution_status") == "completed_with_field_failures" and not container.get("failed_fields"):
            container["execution_status"] = "completed"


def normalise_alternatives(bundle: Any) -> list[dict]:
    if isinstance(bundle, list):
        return [item for item in bundle if isinstance(item, dict)]
    flattened = []
    if isinstance(bundle, dict):
        for source, value in bundle.items():
            for item in value if isinstance(value, list) else [value]:
                if isinstance(item, dict):
                    flattened.append({**item, "source": item.get("source") or source})
    return flattened
