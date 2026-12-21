"""
Import human reference tables without changing their scientific content.
"""
from __future__ import annotations

import csv
import re
import unicodedata
from pathlib import Path

from .common import digest, file_digest, load_manifest, read_json, write_csv, write_json

GOLD_COLUMNS = ["document_id", "field_name", "gold_status", "gold_value", "accepted_values", "notes"]
ID_NORMALISATIONS = ("identity", "spaces_to_underscores")


def _table(path: Path) -> tuple[list[str], list[dict]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        headers = reader.fieldnames or []
        if not headers or len(headers) != len(set(headers)):
            raise ValueError("Reference CSV headers must be nonempty and unique")
        rows = list(reader)
    if any(None in row or any(value is None for value in row.values()) for row in rows):
        raise ValueError("Reference CSV has a row with a different number of columns")
    return headers, rows


def _label(value: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKC", value).casefold() if c.isalnum())


def draft_mapping(schema_path: Path, reference_path: Path, output_path: Path, *,
                  id_column: str, id_normalisation: str = "identity") -> Path:
    """
    Suggest only direct header matches; semantic aliases need explicit mapping.
    """
    if output_path.exists():
        raise ValueError("Mapping already exists; preserve the existing mapping")
    schema = read_json(schema_path)
    fields = [field["field_name"] for field in schema["fields"]]
    headers, _ = _table(reference_path)
    if id_column not in headers or id_normalisation not in ID_NORMALISATIONS:
        raise ValueError("Unknown ID column or ID normalisation")
    columns = {}
    for field in fields:
        matches = [header for header in headers if header != id_column and _label(header) == _label(field)]
        columns[field] = matches[0] if len(matches) == 1 else None
    write_json(output_path, {"version": 1, "schema_sha256": digest(schema), "id_column": id_column,
                            "id_normalisation": id_normalisation, "columns": columns})
    return output_path


def import_gold(manifest_path: Path, reference_path: Path, mapping_path: Path,
                output_path: Path) -> Path:
    """
    Convert wide human gold to long format. Blank cells remain unassessed.
    """
    report_path = output_path.with_suffix(".import.json")
    if output_path.exists() or report_path.exists():
        raise ValueError("Imported gold or its report already exists; use a new output path")
    manifest, mapping = load_manifest(manifest_path), read_json(mapping_path)
    fields = [field["field_name"] for field in manifest["schema"]["fields"]]
    if mapping.get("version") != 1 or mapping.get("schema_sha256") != manifest["schema_sha256"]:
        raise ValueError("Mapping schema identity differs from the manifest")
    headers, source_rows = _table(reference_path)
    columns = mapping.get("columns", {})
    id_column = mapping.get("id_column")
    normalisation = mapping.get("id_normalisation")
    if id_column not in headers or normalisation not in ID_NORMALISATIONS:
        raise ValueError("Unknown ID column or ID normalisation")
    if set(columns) != set(fields) or any(not isinstance(columns[f], str) or columns[f] not in headers for f in fields):
        raise ValueError("Map every schema field to an existing reference column; no null mappings are allowed")
    if len(set(columns.values())) != len(fields) or id_column in columns.values():
        raise ValueError("Each reference column must map to one field, separately from the ID column")
    source_by_id = {}
    for row in source_rows:
        identifier = row[id_column].strip()
        if normalisation == "spaces_to_underscores":
            identifier = re.sub(r"\s+", "_", identifier)
        if not identifier or identifier in source_by_id:
            raise ValueError(f"Empty or duplicate normalised reference document ID: {identifier}")
        source_by_id[identifier] = row
    ids = [doc["document_id"] for doc in manifest["documents"]]
    missing = set(ids) - set(source_by_id)
    if missing:
        raise ValueError(f"Reference lacks selected documents: {sorted(missing)}")
    rows = []
    for identifier in ids:
        for field in fields:
            value = source_by_id[identifier][columns[field]]
            rows.append({"document_id": identifier, "field_name": field,
                         "gold_status": "present" if value.strip() else "", "gold_value": value,
                         "accepted_values": "", "notes": "Imported human reference; confirm against the PDF and schema scope."})
    write_csv(output_path, GOLD_COLUMNS, rows)
    write_json(report_path, {"version": 1, "source": str(reference_path), "source_sha256": file_digest(reference_path),
                            "mapping_sha256": file_digest(mapping_path), "manifest_sha256": file_digest(manifest_path),
                            "schema_sha256": manifest["schema_sha256"], "selected_documents": len(ids),
                            "reference_documents": len(source_by_id), "imported_pairs": len(rows),
                            "nonempty_values": sum(row["gold_status"] == "present" for row in rows),
                            "pending_pairs": sum(not row["gold_status"] for row in rows),
                            "unused_document_ids": sorted(set(source_by_id) - set(ids)),
                            "scientific_verification_required": True, "source_values_changed": False})
    return output_path
