"""
Offline, schema-independent evaluation of persisted extraction outputs.

Human ratings are the correctness reference.
Exact match is only a descriptive lexical measure;
model confidence and answer_validation are never gold labels.
This module uses only Python's standard library and does not execute the pipeline.
"""

from __future__ import annotations

import csv
import hashlib
import json
import random
import statistics
import unicodedata
from collections import defaultdict
from pathlib import Path
from typing import Any

from agents.value_constraints import INVALID, coerce_value

SOURCES = ("A", "B", "final")
RECOVERY_FLAGS = {"EXTRACTION_ENABLE_FALLBACK", "EXTRACTION_ENABLE_DEEP_SCAN", "EXTRACTION_ENABLE_VLM"}
RATING_COLUMNS = [
    "document_id", "field_name", "source", "value_correct", "evidence_correct",
    "location_correct", "error_category", "notes", "extracted_value",
    "evidence_excerpt", "page", "needs_human_review", "artifact_sha256",
    "gold_reference_value", "gold_reference_status",
]


def _json(path: Path) -> Any:
    with path.open(encoding="utf-8") as stream:
        return json.load(stream)


def _canonical_hash(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     ensure_ascii=False).encode()).hexdigest()


def _file_hash(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def normalise(value: Any) -> str:
    """
    Conservative lexical comparison: retain punctuation, numbers and units.
    """
    if not isinstance(value, str):
        value = json.dumps(value, ensure_ascii=False, sort_keys=True)
    value = unicodedata.normalize("NFC", value).casefold()
    value = value.translate(str.maketrans({chr(c): "-" for c in range(0x2010, 0x2016)}))
    return " ".join(value.split())


def _cell(value: Any) -> Any:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "1" if value else "0"
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False)
    return value


def _schema_value_check(value: Any, status: str, available: bool,
                        constraints: dict | None) -> tuple[bool | None, list[str]]:
    """
    Check the stored JSON value without silently repairing/coercing outputs.
    """
    if not available:
        return None, []
    if value is None:
        if status in {"found", "inferred"}:
            return False, ["A found/inferred output has no stored value."]
        return None, []
    try:
        coerced = coerce_value(value, constraints)
        if coerced is INVALID:
            return False, ["Stored value fails executable schema type or constraints."]
        original_json = json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False)
        normalised_json = json.dumps(coerced, sort_keys=True, ensure_ascii=False, allow_nan=False)
        if original_json != normalised_json:
            return False, ["Stored JSON type/value differs from the executable schema's normalised value; no repair was applied."]
    except (ValueError, TypeError, OverflowError) as exc:
        return False, [f"Executable schema check failed: {type(exc).__name__}."]
    return True, []


def _write_csv(path: Path, rows: list[dict], columns: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: _cell(row.get(key)) for key in columns})


def _manifest(path: Path) -> tuple[dict, list[str]]:
    manifest = _json(Path(path))
    if manifest.get("version") != 1:
        raise ValueError("Unsupported manifest version; expected 1.")
    if _canonical_hash(manifest["schema"]) != manifest.get("schema_sha256"):
        raise ValueError("Manifest schema fingerprint does not match its schema snapshot.")
    fields = [field["field_name"] for field in manifest["schema"]["fields"]]
    if not fields or len(fields) != len(set(fields)):
        raise ValueError("Manifest must contain unique, non-empty schema fields.")
    ids, hashes = set(), set()
    for document in manifest["documents"]:
        identifier, digest = document["document_id"], document["source_sha256"]
        if not identifier or not digest or identifier in ids or digest in hashes:
            raise ValueError("Manifest contains an empty or duplicate document/source identity.")
        ids.add(identifier)
        hashes.add(digest)
    if not ids:
        raise ValueError("Manifest contains no documents.")
    return manifest, fields


def _by_field(payload: Any, *, key: str) -> dict[str, dict]:
    entries = payload.get(key, []) if isinstance(payload, dict) else []
    result = {}
    for entry in entries:
        field = entry.get("field_name")
        if not field or field in result:
            raise ValueError(f"Missing or duplicate field in {key} output.")
        result[field] = entry
    return result


def load_records(manifest_path: Path, run_dir: Path) -> tuple[list[dict], dict]:
    """
    Match output folders by PDF SHA256; folder names are not identifiers.
    """
    manifest, fields = _manifest(Path(manifest_path))
    constraints_by_field = {field["field_name"]: field.get("validation_constraints")
                            for field in manifest["schema"]["fields"]}
    run_dir = Path(run_dir)
    if not run_dir.is_dir():
        raise ValueError(f"Run directory does not exist: {run_dir}")
    snapshot = run_dir / "schema_used.json"
    if not snapshot.exists():
        raise ValueError("Run has no schema_used.json; schema compatibility cannot be verified.")
    if _canonical_hash(_json(snapshot)) != manifest["schema_sha256"]:
        raise ValueError("Run schema differs from the frozen evaluation manifest schema.")
    runs = {}
    for identity_path in sorted(run_dir.rglob("source_document.json")):
        relative = identity_path.relative_to(run_dir)
        if any(part in {".history", "attempts"} for part in relative.parts):
            continue
        identity = _json(identity_path)
        digest = identity.get("source_sha256")
        if not digest:
            raise ValueError(f"Missing PDF fingerprint: {identity_path}")
        if digest in runs:
            raise ValueError(f"Duplicate output source identity for {digest}.")
        runs[digest] = (identity_path.parent, identity)
    records, document_metadata = [], {}
    for document in manifest["documents"]:
        identifier = document["document_id"]
        pdf = Path(document.get("pdf", ""))
        if document.get("pdf") and pdf.is_file() and _file_hash(pdf) != document["source_sha256"]:
            raise ValueError(f"Source PDF changed after preparation: {identifier}")
        folder, identity = runs.get(document["source_sha256"], (None, {}))
        entries: dict[str, dict[str, tuple[dict, Path | None]]] = {s: {} for s in SOURCES}
        field_folders = {}
        aggregate = {}
        if folder:
            final_path = folder / "final_response.json"
            expected_final_hash = identity.get("final_response_sha256")
            if expected_final_hash and (not final_path.is_file() or _file_hash(final_path) != expected_final_hash):
                raise ValueError(f"Final response changed after recorded execution: {identifier}")
            if final_path.exists():
                aggregate = _json(final_path)
                entries["final"] = {k: (v, final_path) for k, v in
                                    _by_field(aggregate, key="final_fields").items()}
            for source, filename in (("A", "task_2a_extractor_a.json"),
                                     ("B", "task_2b_extractor_b.json")):
                path = folder / filename
                if path.exists():
                    entries[source] = {k: (v, path) for k, v in
                                       _by_field(_json(path), key="fields").items()}
            fields_root = folder / "fields"
            for field_folder in sorted(fields_root.iterdir()) if fields_root.is_dir() else []:
                if not field_folder.is_dir() or field_folder.name.startswith("."):
                    continue
                local_field = None
                for source, filename in (("final", "field_final.json"),
                                         ("A", "task_2a_extractor_a.json"),
                                         ("B", "task_2b_extractor_b.json")):
                    path = field_folder / filename
                    if not path.exists():
                        continue
                    payload = _json(path)
                    items = {payload.get("field_name"): payload} if source == "final" else _by_field(payload, key="fields")
                    if len(items) != 1 or None in items:
                        raise ValueError(f"Expected exactly one field in {path}.")
                    field, candidate = next(iter(items.items()))
                    if local_field is not None and field != local_field:
                        raise ValueError(f"Mismatched field identity inside {field_folder}.")
                    local_field = field

                    # Per-field checkpoints are authoritative; aggregate may be stale.
                    if field in field_folders and field_folders[field] != field_folder:
                        raise ValueError(f"Duplicate field directory for {field}.")
                    field_folders[field] = field_folder
                    entries[source][field] = (candidate, path)
        quality = aggregate.get("quality_status")
        unknown_fields = set().union(*(set(v) for v in entries.values())) - set(fields)
        if unknown_fields:
            raise ValueError(f"Output contains fields outside the frozen schema: {sorted(unknown_fields)}")
        if quality is None and folder and (folder / "task_4_quality.json").exists():
            gate = _json(folder / "task_4_quality.json")
            quality = "passed" if gate.get("overall_passed") is True else "failed" if gate.get("overall_passed") is False else None
        timings = _json(folder / "timings.json") if folder and (folder / "timings.json").exists() else None
        document_metadata[identifier] = {
            "available": folder is not None,
            "execution_status": identity.get("execution_status", "missing"),
            "quality_status": quality, "timings": timings,
        }
        for field in fields:
            field_folder = field_folders.get(field)
            fallback = {}
            for source in ("A", "B"):
                path = field_folder / f"fallback_decision_{source.lower()}.json" if field_folder else None
                fallback[source] = _json(path) if path and path.exists() else None
            for source in SOURCES:
                candidate, path = entries[source].get(field, ({}, None))
                location = candidate.get("location") or {}
                decision = fallback.get(source)
                flag = candidate.get("needs_human_review")
                value = candidate.get("final_value", candidate.get("value"))
                stored_status = candidate.get("status", "missing")
                schema_valid, schema_errors = _schema_value_check(
                    value, stored_status, path is not None, constraints_by_field[field])
                records.append({
                    "document_id": identifier, "field_name": field, "source": source,
                    "available": path is not None, "status": stored_status,
                    "extracted_value": value,
                    "schema_value_valid": schema_valid, "schema_value_errors": schema_errors,
                    "evidence_excerpt": candidate.get("evidence_excerpt"),
                    "verbatim": candidate.get("verbatim"), "location": location,
                    "page": location.get("page"),
                    "needs_human_review": flag if isinstance(flag, bool) else None,
                    "selected_source": candidate.get("selected_source"),
                    "fallback_triggered": decision.get("triggered") if decision else None,
                    "fallback_reasons": decision.get("reasons", []) if decision else [],
                    "fallback_selected": str(candidate.get("selected_source", "")).startswith("fallback_") if source == "final" and path else None,
                    "artifact_path": str(path) if path else None,
                    "artifact_sha256": _file_hash(path) if path else None,
                    "execution_status": identity.get("execution_status", "missing"),
                    "quality_status": quality,
                    "supporting_evidence": candidate.get("supporting_evidence", []),
                    "review_reasons": candidate.get("review_reasons", []),
                })
    expected_digests = {d["source_sha256"] for d in manifest["documents"]}
    run_config = _json(run_dir / "run_config.json") if (run_dir / "run_config.json").exists() else None
    if run_config is None and (run_dir / "bootstrap_contract.json").is_file():

        # Retain actual recorded legacy controls.
        run_config = {**_json(run_dir / "bootstrap_contract.json"), "configuration": "dual",
                      "planning_mode": "model_generated", "documents": []}
    return records, {"documents": document_metadata, "run_config": run_config,
                     "extra_output_sources": sorted(set(runs) - expected_digests)}


def prepare_annotations(manifest_path: Path, run_dir: Path, output_dir: Path, *,
                        gold_path: Path | None = None, reference_scope: str = "primary_pdf",
                        reference_source: Path | None = None) -> dict:
    """Create blank manual ratings and source-linked review cases without overwrite."""
    records, metadata = load_records(manifest_path, run_dir)
    if reference_scope not in {"primary_pdf", "published_gold"}:
        raise ValueError("Unknown annotation reference scope")
    if reference_scope == "published_gold" and gold_path is None:
        raise ValueError("Published-gold annotations require a gold CSV")
    gold = _read_gold(Path(gold_path), {(r["document_id"], r["field_name"]) for r in records}) if gold_path else {}
    citation = _json(Path(reference_source)) if reference_source else None
    if citation and citation.get("pdf") and _file_hash(Path(citation["pdf"])) != citation.get("pdf_sha256"):
        raise ValueError("Published reference PDF identity changed")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    targets = [output_dir / "ratings.csv", output_dir / "review_cases.json"]
    if any(path.exists() for path in targets):
        raise ValueError("Annotation files already exist; choose a new directory to preserve human work.")
    rows = [{**record, "value_correct": "", "evidence_correct": "", "location_correct": "",
             "error_category": "", "notes": "",
             "gold_reference_value": gold.get((record["document_id"], record["field_name"]), {}).get("gold_value", ""),
             "gold_reference_status": gold.get((record["document_id"], record["field_name"]), {}).get("gold_status", "")}
            for record in records]
    _write_csv(targets[0], rows, RATING_COLUMNS)
    manifest, _ = _manifest(manifest_path)
    targets[1].write_text(json.dumps({
        "version": 1, "run_dir": str(Path(run_dir).resolve()),
        "schema_sha256": manifest["schema_sha256"], "schema": manifest["schema"],
        "documents": manifest["documents"], "records": records, "metadata": metadata,
        "ratings_binding": "artifact_sha256",
        "reference_scope": reference_scope,
        "gold_file_sha256": _file_hash(Path(gold_path)) if gold_path else None,
        "reference_source": citation,
        "instructions": ("One evaluator compares values with the published reference only. Leave evidence/location ratings blank. "
                         "Score agreement with that reference, not independently established primary-source correctness. "
                         "Record wording equivalences and scope discrepancies in notes." if reference_scope == "published_gold" else
                         "Judge against the original PDF and field definition. Leave unassessed cells blank; never infer correctness from model confidence or agreement."),
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return {"ratings": str(targets[0]), "review_cases": str(targets[1]), "rows": len(rows)}


def _read_gold(path: Path, expected: set[tuple[str, str]]) -> dict:
    result = {}
    with Path(path).open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        if not {"document_id", "field_name", "gold_status", "gold_value"}.issubset(reader.fieldnames or []):
            raise ValueError("Gold CSV lacks required columns.")
        for row in reader:
            key = row["document_id"], row["field_name"]
            if key not in expected or key in result:
                raise ValueError(f"Unknown or duplicate gold row: {key}")
            status = row["gold_status"].strip()
            if status not in {"", "present", "not_reported", "ambiguous"}:
                raise ValueError(f"Invalid gold_status: {status}")
            if status == "present" and not row["gold_value"].strip():
                raise ValueError(f"Present gold requires a value: {key}")
            if status == "not_reported" and row["gold_value"].strip():
                raise ValueError(f"Not-reported gold must have a blank gold_value: {key}")
            alternatives = json.loads(row.get("accepted_values") or "[]")
            if not isinstance(alternatives, list) or any(not isinstance(v, (str, int, float, bool)) for v in alternatives):
                raise ValueError("accepted_values must be a JSON list of scalar alternatives.")
            result[key] = {**row, "gold_status": status, "accepted_values": alternatives}
    return result


def _rating_number(value: str, allowed: set[float], label: str) -> float | None:
    if not value.strip():
        return None
    try:
        number = float(value)
    except ValueError as exc:
        raise ValueError(f"Invalid {label}: {value}") from exc
    if number not in allowed:
        raise ValueError(f"Invalid {label}: {value}; expected {sorted(allowed)} or blank.")
    return number


def _read_ratings(path: Path | None, expected: set[tuple[str, str, str]]) -> dict:
    if path is None:
        return {}
    result = {}
    review_cases = Path(path).parent / "review_cases.json"
    annotation_metadata = _json(review_cases) if review_cases.is_file() else {}
    require_artifact_binding = annotation_metadata.get("ratings_binding") == "artifact_sha256"
    with Path(path).open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        required = {"document_id", "field_name", "source", "value_correct", "evidence_correct", "location_correct"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError("Ratings CSV lacks required columns.")
        if require_artifact_binding and "artifact_sha256" not in (reader.fieldnames or []):
            raise ValueError("Generated ratings require the readonly artifact_sha256 column.")
        for row in reader:
            if annotation_metadata.get("reference_scope") == "published_gold" and any(
                    row.get(key, "").strip() for key in ("evidence_correct", "location_correct")):
                raise ValueError("Published gold values cannot rate evidence or location correctness; leave these blank")
            key = row["document_id"], row["field_name"], row["source"]
            if key not in expected or key in result:
                raise ValueError(f"Unknown or duplicate ratings row: {key}")
            result[key] = {
                "value_score": _rating_number(row["value_correct"], {0.0, 0.5, 1.0}, "value_correct"),
                "evidence_score": _rating_number(row["evidence_correct"], {0.0, 1.0}, "evidence_correct"),
                "location_score": _rating_number(row["location_correct"], {0.0, 1.0}, "location_correct"),
                "error_category": row.get("error_category", ""), "notes": row.get("notes", ""),
                "_rated_extracted_value": row.get("extracted_value"),
                "_rated_evidence_excerpt": row.get("evidence_excerpt"),
                "_rated_page": row.get("page"),
                "_rated_artifact_sha256": row.get("artifact_sha256"),
            }
    return result


def _ratio(numerator: float, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def _technical_failure(status: Any) -> bool:
    return str(status).endswith("failed") or status == "field_failures"


def document_bootstrap(rows: list[dict], metric, *, samples: int = 2000, seed: int = 42) -> dict:
    """
    Cluster bootstrap preserving all fields and paired scores in each article.
    """
    point = metric(rows)
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["document_id"]].append(row)
    ids = sorted(grouped)
    if point is None or len(ids) < 2 or samples <= 0:
        return {"estimate": point, "ci95": None, "documents": len(ids), "bootstrap_samples": 0}
    randomizer = random.Random(seed)
    estimates = []
    for _ in range(samples):
        sample = [row for identifier in randomizer.choices(ids, k=len(ids)) for row in grouped[identifier]]
        estimate = metric(sample)
        if estimate is not None:
            estimates.append(estimate)
    estimates.sort()
    if not estimates:
        interval = None
    else:
        interval = [estimates[int(0.025 * (len(estimates) - 1))], estimates[int(0.975 * (len(estimates) - 1))]]
    return {"estimate": point, "ci95": interval, "documents": len(ids), "bootstrap_samples": len(estimates)}


def _metrics(rows: list[dict], *, bootstrap_samples: int, seed: int) -> dict:
    eligible = [r for r in rows if r["gold_eligible"]]
    judged = [r for r in eligible if r["value_score"] is not None]
    complete = sum(r["value_score"] == 1 for r in judged)
    partial = sum(r["value_score"] == 0.5 for r in judged)
    joint = [r for r in eligible if r["evidence_score"] is not None and r["location_score"] is not None]
    triple = [r for r in joint if r["value_score"] is not None]
    return {
        "expected": len(rows), "gold_eligible": len(eligible),
        "gold_pending_or_ambiguous": len(rows) - len(eligible),
        "available": sum(r["available"] for r in rows),
        "missing": sum(not r["available"] for r in rows),
        "technical_failed": sum(r["status"] == "failed" or (not r["available"] and _technical_failure(r["execution_status"])) for r in rows),
        "value_constraint_assessed": sum(r["schema_value_valid"] is not None for r in rows),
        "value_constraint_valid": sum(r["schema_value_valid"] is True for r in rows),
        "value_constraint_invalid": sum(r["schema_value_valid"] is False for r in rows),
        "value_constraint_valid_rate": _ratio(sum(r["schema_value_valid"] is True for r in rows), sum(r["schema_value_valid"] is not None for r in rows)),
        "human_assessed": len(judged), "human_assessment_coverage": _ratio(len(judged), len(eligible)),
        "complete_correct": complete, "partial_correct": partial,
        "complete_accuracy_among_assessed": _ratio(complete, len(judged)),
        "partial_credit_among_assessed": _ratio(sum(r["value_score"] for r in judged), len(judged)),
        "demonstrated_complete_success_over_gold_eligible": _ratio(complete, len(eligible)),
        "human_complete_accuracy_ci": document_bootstrap(judged, lambda items: _ratio(sum(r["value_score"] == 1 for r in items), len(items)), samples=bootstrap_samples, seed=seed),
        "human_partial_credit_ci": document_bootstrap(judged, lambda items: _ratio(sum(r["value_score"] for r in items), len(items)), samples=bootstrap_samples, seed=seed),
        "normalised_exact_matches": sum(r["normalized_exact"] is True for r in eligible),
        "normalised_exact_among_gold_eligible": _ratio(sum(r["normalized_exact"] is True for r in eligible), len(eligible)),
        "evidence_assessed": sum(r["evidence_score"] is not None for r in eligible),
        "evidence_accuracy_among_assessed": _ratio(sum(r["evidence_score"] == 1 for r in eligible), sum(r["evidence_score"] is not None for r in eligible)),
        "location_assessed": sum(r["location_score"] is not None for r in eligible),
        "location_accuracy_among_assessed": _ratio(sum(r["location_score"] == 1 for r in eligible), sum(r["location_score"] is not None for r in eligible)),
        "provenance_joint_assessed": len(joint),
        "provenance_joint_correct_among_assessed": _ratio(sum(r["evidence_score"] == 1 and r["location_score"] == 1 for r in joint), len(joint)),
        "value_evidence_location_joint_assessed": len(triple),
        "value_evidence_location_joint_complete": _ratio(sum(r["value_score"] == r["evidence_score"] == r["location_score"] == 1 for r in triple), len(triple)),
    }


def _comparisons(records: list[dict], *, bootstrap_samples: int, seed: int) -> dict:
    groups = defaultdict(dict)
    for row in records:
        groups[row["document_id"], row["field_name"]][row["source"]] = row
    pairs, agreements = [], []
    for (document, field), sources in groups.items():
        a, b, final = (sources[s] for s in SOURCES)
        nonempty = lambda r: r["available"] and r["status"] not in {"failed", "missing", "ambiguous"} and r["extracted_value"] not in (None, "")
        if nonempty(a) and nonempty(b):
            agreement = normalise(a["extracted_value"]) == normalise(b["extracted_value"])
            agreements.append({"document_id": document, "field_name": field, "agreement": agreement,
                               "a_score": a["value_score"] if a["gold_eligible"] else None,
                               "b_score": b["value_score"] if b["gold_eligible"] else None,
                               "final_score": final["value_score"] if final["gold_eligible"] else None})
        if a["gold_eligible"] and a["value_score"] is not None and final["value_score"] is not None:
            pairs.append({"document_id": document, "field_name": field, "a_score": a["value_score"], "final_score": final["value_score"]})
    by_agreement = {}
    for state, label in ((True, "agreement"), (False, "disagreement")):
        subset = [r for r in agreements if r["agreement"] is state]
        both_judged = [r for r in subset if r["a_score"] is not None and r["b_score"] is not None]
        final_judged = [r for r in subset if r["final_score"] is not None]
        by_agreement[label] = {
            "pairs": len(subset), "both_extractors_assessed": len(both_judged),
            "both_extractors_complete_correct": sum(r["a_score"] == r["b_score"] == 1 for r in both_judged),
            "both_extractors_incorrect_or_incomplete": sum(r["a_score"] < 1 and r["b_score"] < 1 for r in both_judged),
            "final_assessed": len(final_judged),
            "final_complete_accuracy": _ratio(sum(r["final_score"] == 1 for r in final_judged), len(final_judged)),
        }
    delta = lambda items: _ratio(sum((r["final_score"] == 1) - (r["a_score"] == 1) for r in items), len(items))
    return {
        "comparison_scope": "Primary A/B candidate outputs versus full final workflow; not an independently executed single-extractor baseline.",
        "lexical_agreement_pairs": len(agreements),
        "lexical_agreement_rate": _ratio(sum(r["agreement"] for r in agreements), len(agreements)),
        "conditional_results": by_agreement,
        "false_agreement": by_agreement["agreement"]["both_extractors_incorrect_or_incomplete"],
        "paired_A_final_assessed": len(pairs),
        "corrected_A_errors": sum(r["a_score"] < 1 and r["final_score"] == 1 for r in pairs),
        "introduced_errors_vs_A": sum(r["a_score"] == 1 and r["final_score"] < 1 for r in pairs),
        "paired_complete_accuracy_difference_final_minus_A": document_bootstrap(pairs, delta, samples=bootstrap_samples, seed=seed),
    }


def _review_metrics(records: list[dict], *, value_only: bool = False) -> dict:
    final = [r for r in records if r["source"] == "final"]
    eligible = [r for r in final if r["gold_eligible"] and r["needs_human_review"] is not None]
    assessed = []
    for row in eligible:
        if value_only:
            reference = None if row["value_score"] is None else row["value_score"] < 1
        elif ((row["value_score"] is not None and row["value_score"] < 1)
              or row["evidence_score"] == 0 or row["location_score"] == 0):
            reference = True
        elif row["value_score"] == row["evidence_score"] == row["location_score"] == 1:
            reference = False
        else:
            reference = None
        if reference is not None:
            assessed.append((row["needs_human_review"], reference))
    tp = sum(flag and reference for flag, reference in assessed)
    fp = sum(flag and not reference for flag, reference in assessed)
    fn = sum(not flag and reference for flag, reference in assessed)
    tn = sum(not flag and not reference for flag, reference in assessed)
    known = [r for r in final if r["needs_human_review"] is not None]
    return {"flag_known": len(known), "flagged": sum(r["needs_human_review"] for r in known),
            "flag_rate": _ratio(sum(r["needs_human_review"] for r in known), len(known)),
            "human_assessed_with_flag": len(assessed), "true_positive": tp, "false_positive": fp,
            "false_negative": fn, "true_negative": tn,
            "human_reference_unassessed_with_flag": len(eligible) - len(assessed),
            "precision": _ratio(tp, tp + fp), "recall": _ratio(tp, tp + fn),
            "reference": "Human final value score below 1 (incorrect or incomplete); ignores provenance correctness." if value_only else
                         "Human value below 1 OR evidence=0 OR location=0 is a positive. Only value=evidence=location=1 is a negative; incomplete ratings are otherwise unassessed. Never model answer_validation."}


def score(manifest_path: Path, gold_path: Path, run_dir: Path, ratings_path: Path | None,
          output_dir: Path, *, bootstrap_samples: int = 2000, seed: int = 42,
          label: str = "full") -> dict:
    """
    Score saved outputs, reporting all coverage denominators explicitly.
    """
    if bootstrap_samples < 0:
        raise ValueError("bootstrap_samples must be non-negative.")
    records, metadata = load_records(Path(manifest_path), Path(run_dir))
    annotations_path = Path(ratings_path).parent / "review_cases.json" if ratings_path else None
    annotation_metadata = _json(annotations_path) if annotations_path and annotations_path.is_file() else {}
    reference_scope = annotation_metadata.get("reference_scope", "unspecified")
    if annotation_metadata.get("gold_file_sha256") and annotation_metadata["gold_file_sha256"] != _file_hash(Path(gold_path)):
        raise ValueError("Gold reference changed after annotation export; export new ratings")
    expected = {(r["document_id"], r["field_name"]) for r in records}
    gold = _read_gold(Path(gold_path), expected)
    ratings = _read_ratings(Path(ratings_path) if ratings_path else None,
                            {(r["document_id"], r["field_name"], r["source"]) for r in records})
    for row in records:
        key = row["document_id"], row["field_name"]
        reference = gold.get(key, {})
        status = reference.get("gold_status", "")
        row.update({"gold_status": status, "gold_value": reference.get("gold_value"),
                    "accepted_values": reference.get("accepted_values", []),
                    "gold_eligible": status in {"present", "not_reported"},
                    "value_score": None, "evidence_score": None, "location_score": None,
                    "error_category": "", "notes": ""})
        row.update(ratings.get((*key, row["source"]), {}))
        for rated_key, actual_key, description in (("_rated_extracted_value", "extracted_value", "extracted value"),
                                                  ("_rated_evidence_excerpt", "evidence_excerpt", "evidence excerpt"),
                                                  ("_rated_page", "page", "page"),
                                                  ("_rated_artifact_sha256", "artifact_sha256", "authoritative artifact")):
            rated_value = row.pop(rated_key, None)
            actual_value = str(_cell(row[actual_key]))
            if actual_key == "evidence_excerpt" and rated_value is not None:
                # CSV editors can change embedded newline conventions without changing evidence.
                rated_value = rated_value.replace("\r\n", "\n").replace("\r", "\n")
                actual_value = actual_value.replace("\r\n", "\n").replace("\r", "\n")
            if rated_value is not None and rated_value != actual_value:
                raise ValueError(f"Ratings refer to a different {description}: {(*key, row['source'])}")
        if not row["gold_eligible"]:
            row["normalized_exact"] = None
        elif not row["available"] or row["status"] == "failed" or row["schema_value_valid"] is False:
            row["normalized_exact"] = False
        elif status == "not_reported":
            row["normalized_exact"] = row["extracted_value"] is None and row["status"] == "not_reported"
        else:
            values = [reference["gold_value"], *reference["accepted_values"]]
            row["normalized_exact"] = row["extracted_value"] is not None and any(normalise(row["extracted_value"]) == normalise(v) for v in values)
    by_source = {source: _metrics([r for r in records if r["source"] == source], bootstrap_samples=bootstrap_samples, seed=seed) for source in SOURCES}
    fallback = [r for r in records if r["source"] in {"A", "B"} and r["fallback_triggered"] is not None]
    final = [r for r in records if r["source"] == "final"]
    final_available = [r for r in final if r["available"]]
    agent_lookup = {(r["document_id"], r["field_name"]): [] for r in final}
    for row in fallback:
        agent_lookup[row["document_id"], row["field_name"]].append(row["fallback_triggered"])
    known_fields = [values for values in agent_lookup.values() if values]
    manifest, fields = _manifest(Path(manifest_path))
    human_errors = [r for r in final if r["gold_eligible"] and r["value_score"] is not None and r["value_score"] < 1]
    error_categories = defaultdict(int)
    for row in human_errors:
        error_categories[str(row["error_category"] or "").strip() or "unspecified"] += 1
    documents_metadata = metadata["documents"]
    timing_values = []
    for detail in documents_metadata.values():
        seconds = ((detail.get("timings") or {}).get("agents") or {}).get("total_seconds")
        if detail["execution_status"] == "completed" and isinstance(seconds, (float, int)) and seconds >= 0:
            timing_values.append(seconds)
    summary = {
        "version": 1, "label": label, "schema_sha256": manifest["schema_sha256"],
        "reference_scope": reference_scope,
        "reference_source": annotation_metadata.get("reference_source"),
        "reference_interpretation": ("Single-evaluator agreement with a published secondary reference. Evidence/location correctness "
                                     "and benefit to human error detection are not established." if reference_scope == "published_gold" else
                                     "Use the declared annotation protocol; unspecified reference scope cannot establish primary-source validity."),
        "_evaluation": {
            "code_sha256": {"evaluation/scoring.py": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()},
            "bootstrap_seed": seed, "bootstrap_samples": bootstrap_samples,
        },
        "documents_expected": len(manifest["documents"]), "fields_per_document": len(fields),
        "document_sources": {d["document_id"]: d["source_sha256"] for d in manifest["documents"]},
        "gold_reference_sha256": _canonical_hash([
            {"document_id": key[0], "field_name": key[1],
             "gold_status": gold.get(key, {}).get("gold_status", ""),
             "gold_value": gold.get(key, {}).get("gold_value", ""),
             "accepted_values": gold.get(key, {}).get("accepted_values", [])}
            for key in sorted(expected)]),
        "gold_rows_expected": len(expected), "gold_rows_provided": len(gold),
        "gold_eligible_pairs": sum(gold.get(key, {}).get("gold_status") in {"present", "not_reported"} for key in expected),
        "sources": by_source,
        "rq2": _comparisons(records, bootstrap_samples=bootstrap_samples, seed=seed),
        "human_review": _review_metrics(records),
        "human_review_value_only": _review_metrics(records, value_only=True),
        "human_final_error_categories": {
            "incorrect_or_incomplete_assessed": len(human_errors),
            "counts": dict(sorted(error_categories.items())),
            "reference": "Human final value score below 1 on eligible gold; blank categories are unspecified.",
        },
        "final_provenance_presence": {
            "available_final_outputs": len(final_available),
            "with_nonempty_excerpt": sum(bool(str(r["evidence_excerpt"] or "").strip()) for r in final_available),
            "with_page": sum(r["page"] is not None for r in final_available),
            "with_source_file": sum(bool(r["location"].get("source_file")) for r in final_available),
            "interpretation": "Automatic presence checks only; they do not establish that evidence or location is correct.",
        },
        "fallback": {
            "agent_decisions_recorded": len(fallback), "agent_triggered": sum(bool(r["fallback_triggered"]) for r in fallback),
            "agent_trigger_rate": _ratio(sum(bool(r["fallback_triggered"]) for r in fallback), len(fallback)),
            "fields_with_recorded_decisions": len(known_fields),
            "fields_any_triggered": sum(any(values) for values in known_fields),
            "field_any_trigger_rate": _ratio(sum(any(values) for values in known_fields), len(known_fields)),
            "final_values_available": len(final_available), "final_selected_fallback": sum(bool(r["fallback_selected"]) for r in final_available),
            "final_selected_fallback_rate": _ratio(sum(bool(r["fallback_selected"]) for r in final_available), len(final_available)),
        },
        "metadata": metadata,
        "execution": {
            "documents_available": sum(d["available"] for d in documents_metadata.values()),
            "documents_completed": sum(d["execution_status"] == "completed" for d in documents_metadata.values()),
            "documents_technical_failed": sum(_technical_failure(d["execution_status"]) for d in documents_metadata.values()),
            "documents_quality_known": sum(d["quality_status"] in {"passed", "failed"} for d in documents_metadata.values()),
            "documents_quality_failed": sum(d["quality_status"] == "failed" for d in documents_metadata.values()),
        },
        "timings": {
            "measurement": "Recorded agents wall-clock total for completed documents only; excludes missing documents and does not measure end-to-end PDF preprocessing.",
            "documents_measured": len(timing_values),
            "mean_seconds": statistics.mean(timing_values) if timing_values else None,
            "median_seconds": statistics.median(timing_values) if timing_values else None,
        },
        "warnings": [
            "Exact match and extractor agreement are lexical diagnostics, not semantic correctness.",
            "Blank ratings are unassessed, never correct or incorrect by default.",
            "Pending and ambiguous gold are excluded from correctness denominators.",
            "Demonstrated success over all eligible pairs is a conservative observed lower bound when ratings are incomplete.",
            "Bootstrap resamples documents; confidence intervals are omitted with fewer than two assessed documents.",
            "Final versus primary A is a within-run candidate analysis, not a true single-extractor experiment.",
            "Schema value validity checks the stored JSON against executable type/constraint normalisation without modifying it; validity does not establish semantic correctness.",
        ],
    }
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    records_path = output_dir / "records.json"
    records_path.write_text(json.dumps(records, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    summary["records_sha256"] = _file_hash(records_path)
    (output_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    columns = ["document_id", "field_name", "source", "available", "status", "extracted_value", "schema_value_valid", "schema_value_errors", "gold_status", "gold_value", "gold_eligible", "normalized_exact", "value_score", "evidence_score", "location_score", "needs_human_review", "selected_source", "fallback_triggered", "fallback_selected", "quality_status", "execution_status", "artifact_path", "artifact_sha256", "error_category", "notes"]
    _write_csv(output_dir / "records.csv", records, columns)
    for filename, groupkey in (("per_field.csv", "field_name"), ("per_document.csv", "document_id")):
        rows = []
        for group in sorted({r[groupkey] for r in records}):
            for source in SOURCES:
                subset = [r for r in records if r[groupkey] == group and r["source"] == source]
                metrics = _metrics(subset, bootstrap_samples=0, seed=seed)
                rows.append({groupkey: group, "source": source, **{k: v for k, v in metrics.items() if not isinstance(v, dict)}})
        _write_csv(output_dir / filename, rows, list(rows[0]))
    _write_report(output_dir / "report.md", summary)
    return summary


def _write_report(path: Path, summary: dict) -> None:
    fmt = lambda v: "unassessed" if v is None else f"{100*v:.1f}%"
    lines = [f"# Evaluation: {summary['label']}", "", summary.get("reference_interpretation", "Human ratings are the declared correctness reference."),
             "Lexical exact match is reported separately.", "",
             "| Source | Available / expected | Judged / eligible gold | Complete accuracy among judged | Partial-credit accuracy | Lexical exact / eligible gold |",
             "|---|---:|---:|---:|---:|---:|"]
    for source in SOURCES:
        metrics = summary["sources"][source]
        lines.append(f"| {source} | {metrics['available']}/{metrics['expected']} | {metrics['human_assessed']}/{metrics['gold_eligible']} | {fmt(metrics['complete_accuracy_among_assessed'])} | {fmt(metrics['partial_credit_among_assessed'])} | {fmt(metrics['normalised_exact_among_gold_eligible'])} |")
    lines += ["", "## Interpretation", "",
              "A and B are the primary candidate outputs saved in this run. Comparing them with the final workflow describes the effect of recovery and adjudication; it does not replace a separately executed single-extractor baseline.", "",
              "Inspect summary.json for document-clustered bootstrap intervals, agreement and disagreement, false agreement, paired corrections, provenance ratings and review-flag precision/recall. records.csv preserves individual scores and missing outputs.", "",
              f"Human review flag rate: {fmt(summary['human_review']['flag_rate'])}; composite precision: {fmt(summary['human_review']['precision'])}; composite recall: {fmt(summary['human_review']['recall'])}. The reference includes value, evidence and location errors; value-only results are separate in summary.json.", "",
              f"Fallback triggered in {summary['fallback']['fields_any_triggered']}/{summary['fallback']['fields_with_recorded_decisions']} fields with recorded decisions. A fallback value was finally selected in {summary['fallback']['final_selected_fallback']}/{summary['fallback']['final_values_available']} available final outputs.", "",
              f"Documents completed: {summary['execution']['documents_completed']}/{summary['documents_expected']}. Documents failing the model/runtime quality gate: {summary['execution']['documents_quality_failed']}/{summary['execution']['documents_quality_known']} with known quality status. These checks do not replace human correctness ratings.", "",
              f"Final stored values conforming to executable schema normalisation: {summary['sources']['final']['value_constraint_valid']}/{summary['sources']['final']['value_constraint_assessed']} assessed; unresolved null and missing outputs are not counted as valid values.", "",
              "## Limitations", "", *[f"- {warning}" for warning in summary["warnings"]], ""]
    path.write_text("\n".join(lines), encoding="utf-8")


def compare_experiments(scores_dirs: list[Path], output_dir: Path, *,
                        bootstrap_samples: int = 2000, seed: int = 42) -> dict:
    """Pair final human scores across separately executed conditions."""
    if len(scores_dirs) < 2:
        raise ValueError("Provide at least two scored experiment directories.")
    experiments = []
    for folder in map(Path, scores_dirs):
        summary = _json(folder / "summary.json")
        with (folder / "records.csv").open(newline="", encoding="utf-8-sig") as stream:
            finals = {}
            for row in csv.DictReader(stream):
                if row["source"] != "final":
                    continue
                key = row["document_id"], row["field_name"]
                if key in finals:
                    raise ValueError("Duplicate final record in scored experiment.")
                if row["gold_eligible"] == "1" and row["value_score"] != "":
                    finals[key] = _rating_number(row["value_score"], {0, 0.5, 1}, "value_score")
            experiments.append((summary, finals))
    if len({s["schema_sha256"] for s, _ in experiments}) != 1:
        raise ValueError("Experiments use different schemas.")
    if len({_canonical_hash(s["document_sources"]) for s, _ in experiments}) != 1:
        raise ValueError("Experiments use different document source identities.")
    if len({s["gold_reference_sha256"] for s, _ in experiments}) != 1:
        raise ValueError("Experiments were scored against different gold references.")
    if len({s["label"] for s, _ in experiments}) != len(experiments):
        raise ValueError("Experiment labels must be unique.")
    comparisons = []
    baseline, baseline_rows = experiments[0]
    for current, current_rows in experiments[1:]:
        common = sorted(set(baseline_rows) & set(current_rows))
        pairs = [{"document_id": d, "field_name": f, "baseline": baseline_rows[d, f], "current": current_rows[d, f]} for d, f in common]
        configurations = {(s.get("metadata", {}).get("run_config") or {}).get("configuration")
                          for s in (baseline, current)}
        comparison_type = ("agent_count" if configurations == {"single_a", "dual"} else
                           "recovery" if configurations == {"dual", "dual_no_recovery"} else
                           "model" if len(configurations) == 1 and configurations <= {"single_a", "dual", "dual_no_recovery"}
                           and baseline["metadata"]["run_config"].get("model") != current["metadata"]["run_config"].get("model")
                           else "unsupported")
        control_issues = []
        if comparison_type == "model" and all(
                s["metadata"]["run_config"].get("planning_mode") == "model_generated" for s in (baseline, current)):
            comparison_type = "model_pipeline"
        ignored_environment = set()
        if comparison_type == "unsupported":
            control_issues.append("Unsupported or missing experiment configuration pair.")
        for experiment in (baseline, current):
            configuration = experiment.get("metadata", {}).get("run_config") or {}
            mode = configuration.get("configuration")
            environment = configuration.get("environment") or {}
            expected_mode = "dual" if mode == "dual_no_recovery" else mode
            if environment.get("EXTRACTION_EXTRACTOR_MODE") != expected_mode or expected_mode is None:
                control_issues.append(f"Effective extractor mode missing or inconsistent with configuration {mode}.")
            if "EXTRACTOR_MODE" in environment and environment["EXTRACTOR_MODE"] != expected_mode:
                control_issues.append(f"Extractor mode alias inconsistent with configuration {mode}.")
            if comparison_type == "recovery":
                expected_flag = "0" if mode == "dual_no_recovery" else "1"
                if any(environment.get(flag) != expected_flag for flag in RECOVERY_FLAGS):
                    control_issues.append(f"Recovery flags missing or inconsistent with configuration {mode}; expected all {expected_flag}.")
        if comparison_type == "agent_count":
            ignored_environment = {"EXTRACTOR_MODE", "EXTRACTION_EXTRACTOR_MODE"}
        elif comparison_type == "recovery" and not control_issues:
            ignored_environment = RECOVERY_FLAGS
        elif comparison_type in {"model", "model_pipeline"}:
            ignored_environment = {"OLLAMA_MODEL"}
        baseline_controls = _experimental_controls(baseline, ignore_environment=ignored_environment)
        current_controls = _experimental_controls(current, ignore_environment=ignored_environment)
        if comparison_type in {"model", "model_pipeline"} and baseline_controls is not None and current_controls is not None:
            modes = {c["planning_mode"] for c in (baseline_controls, current_controls)}
            if modes == {"model_generated"}:
                comparison_type = "model_pipeline"
                for controls in (baseline_controls, current_controls):
                    for document in controls["documents"]:
                        document.pop("query_sha256")
            elif modes != {"fixed_queries"}:
                control_issues.append("Cannot isolate model effects across different query-planning protocols.")
            for experiment, controls in ((baseline, baseline_controls), (current, current_controls)):
                config = experiment["metadata"]["run_config"]
                text_model = config["model"].removeprefix("ollama/")
                visual_model = config["environment"].get("OLLAMA_VLM_MODEL", "qwen3-vl:30b").removeprefix("ollama/")
                if text_model not in controls["models"]:
                    control_issues.append("Text model identity missing from measured model digests.")
                if config["environment"].get("OLLAMA_MODEL") != config["model"]:
                    control_issues.append("Effective text model inconsistent with recorded model.")
                # Retain a shared model's digest when it is also used for visual recovery.
                controls["models"] = {k: v for k, v in controls["models"].items()
                                      if k != text_model or k == visual_model}
                controls.pop("model")
        differences = None if baseline_controls is None or current_controls is None else [
            key for key in baseline_controls if baseline_controls[key] != current_controls[key]]
        if differences is None:
            control_issues.append("Measured code, packages, model identities, query or index controls are missing.")
        elif differences:
            control_issues.append("Other measured controls differ: " + ", ".join(differences) + ".")
        controlled = differences == [] and not control_issues
        comparisons.append({
            "baseline": baseline["label"], "condition": current["label"],
            "paired_assessed": len(pairs),
            "baseline_assessed": len(baseline_rows), "condition_assessed": len(current_rows),
            "complete_accuracy_difference": document_bootstrap(pairs, lambda rows: _ratio(sum((r["current"] == 1) - (r["baseline"] == 1) for r in rows), len(rows)), samples=bootstrap_samples, seed=seed),
            "partial_credit_difference": document_bootstrap(pairs, lambda rows: _ratio(sum(r["current"] - r["baseline"] for r in rows), len(rows)), samples=bootstrap_samples, seed=seed),
            "corrected": sum(r["baseline"] < 1 and r["current"] == 1 for r in pairs),
            "introduced": sum(r["baseline"] == 1 and r["current"] < 1 for r in pairs),
            "configuration_baseline": (baseline.get("metadata", {}).get("run_config") or {}).get("configuration"),
            "configuration_condition": (current.get("metadata", {}).get("run_config") or {}).get("configuration"),
            "shared_controls_verified": controlled,
            "comparison_type": comparison_type,
            "queries_may_differ": comparison_type == "model_pipeline",
            "control_differences": differences,
            "control_issues": control_issues,
            "interpretation": ("Shared measured controls match; each text model generates its own queries and performs extraction/resolution." if comparison_type == "model_pipeline" else "Shared measured controls match; only the intended agent-count, recovery or text-model setting differs.") if controlled else "Descriptive paired comparison only: shared controls are missing or differ. Do not attribute the difference solely to the intended configuration change.",
        })
    result = {"version": 1, "comparisons": comparisons,
              "warning": "Only paired, manually assessed final outputs are compared. Missing and unassessed cases remain outside this paired denominator; report condition coverage alongside differences."}
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "comparison.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return result


def _experimental_controls(summary: dict, *, ignore_environment: set[str] | None = None) -> dict | None:
    configuration = summary.get("metadata", {}).get("run_config")
    required = {"model", "base_url", "environment", "code", "packages", "models", "documents"}
    if not isinstance(configuration, dict) or not required.issubset(configuration):
        return None
    if not configuration["models"] or not all(configuration["models"].values()):
        return None
    if not configuration["packages"] or not all(configuration["packages"].values()):
        return None
    documents = configuration["documents"]
    if not documents or any(not d.get("query_sha256") or not d.get("indexed_evidence") for d in documents):
        return None
    return {
        "model": configuration["model"], "base_url": configuration["base_url"],
        "planning_mode": configuration.get("planning_mode", "fixed_queries"),
        "environment": {k: v for k, v in configuration["environment"].items()
                        if k not in (ignore_environment or set())},
        "code": configuration["code"], "packages": configuration["packages"],
        "models": configuration["models"],
        "documents": sorted([{"document_id": d["document_id"], "source_sha256": d["source_sha256"],
                               "query_sha256": d["query_sha256"], "indexed_evidence": d["indexed_evidence"]}
                              for d in documents], key=lambda d: d["document_id"]),
    }
