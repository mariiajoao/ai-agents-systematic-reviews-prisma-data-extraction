"""
Gold-string diagnostics when no independent source-evidence annotations exist.

These measures never establish semantic support, absence, or source correctness.
The reference is used after retrieval, never to construct queries.
"""
from __future__ import annotations

import re
from collections import defaultdict
from pathlib import Path

from .common import digest, file_digest, load_manifest, read_json, write_csv, write_json
from .retrieval import normalize_literal, validated_rankings
from .scoring import _read_gold

LIMITATION = ("Literal presence of a published gold string is a proxy, not evidence recall or correctness. "
              "An occurrence may describe another population or a cited study. A missing match may be a paraphrase, "
              "a non-verbatim gold summary, a reference discrepancy, or a processing/retrieval failure.")


def single_manifest(path: Path) -> tuple[dict, dict]:
    manifest = load_manifest(Path(path))
    if len(manifest["documents"]) != 1:
        raise ValueError("This command processes one PDF; prepare with --pdf or select one --document")
    document = manifest["documents"][0]
    source = Path(document["pdf"])
    if not source.is_file() or file_digest(source) != document["source_sha256"]:
        raise ValueError("Source PDF is missing or changed after preparation")
    return manifest, document


def reference_rows(manifest: dict, gold_path: Path) -> dict:
    return _read_gold(Path(gold_path), {(d["document_id"], f["field_name"])
                     for d in manifest["documents"] for f in manifest["schema"]["fields"]})


def literal_present(needle, text: str) -> bool:
    value = normalize_literal(str(needle))
    return bool(value and re.search(r"(?<!\w)(?<!\d[.,])" + re.escape(value) + r"(?!\w|[.,]\d)", normalize_literal(text)))


def reference_strings(row: dict) -> list:
    if row.get("gold_status") != "present":
        return []
    return [value for value in [row.get("gold_value", ""), *row.get("accepted_values", [])]
            if str(value).strip()]


def textual_values(value) -> str:
    """
    Read content values, not JSON keys; no inferred numerical conversions.
    """
    if isinstance(value, dict):
        return "\n".join(textual_values(v) for k, v in value.items()
                         if k not in {"image_path", "img_obj", "source_file", "warnings", "errors", "bbox", "page",
                                      "page_count", "chunk_index", "width", "height", "confidence", "sha256", "size_bytes"})
    if isinstance(value, list):
        return "\n".join(textual_values(v) for v in value)
    return "" if value is None else str(value)


def read_artifact(path: Path) -> str:
    return textual_values(read_json(path)) if path.suffix.lower() == ".json" else path.read_text(encoding="utf-8")


def _new(path: Path) -> None:
    if path.exists():
        raise ValueError("Output already exists; choose a new directory")
    path.mkdir(parents=True)


def score_retrieval_gold(manifest_path: Path, gold_path: Path, results_dir: Path,
                         output_dir: Path, *, ks=(1, 5, 10)) -> Path:
    single_manifest(manifest_path)
    manifest, fields, metadata, rankings, ks = validated_rankings(manifest_path, results_dir, ks)
    gold = reference_rows(manifest, gold_path)
    records = []
    doc_id = manifest["documents"][0]["document_id"]
    for field in fields:
        reference = gold.get((doc_id, field), {})
        needles = reference_strings(reference)
        for agent in metadata["agents"]:
            for mode in metadata["modes"]:
                rows = rankings.get((doc_id, field, agent, mode), [])
                first = next((row["rank"] for row in rows if any(literal_present(needle, text)
                    for text in [str(row.get("text", "")), *[str(part.get("text", ""))
                        for part in row.get("evidence_window", []) if isinstance(part, dict)]] for needle in needles)), None)
                records.append({"document_id": doc_id, "field_name": field, "agent": agent, "mode": mode,
                    "gold_status": reference.get("gold_status", ""), "gold_value": reference.get("gold_value", ""),
                    "eligible": bool(needles), "ranking_items": len(rows), "first_literal_rank": first,
                    **{f"gold_string_hit_at_{k}": int(first is not None and first <= k) if needles else None for k in ks}})
    groups = {}
    for mode in metadata["modes"]:
        eligible = [row for row in records if row["mode"] == mode and row["eligible"]]
        groups[mode] = {"eligible_units": len(eligible), "excluded_units": sum(
            row["mode"] == mode and not row["eligible"] for row in records),
            **{f"gold_string_hit_at_{k}": sum(row[f"gold_string_hit_at_{k}"] for row in eligible) / len(eligible)
               if eligible else None for k in ks}}
    _new(Path(output_dir))
    write_json(Path(output_dir) / "summary.json", {"version": 1, "reference_scope": "published_gold",
        "schema_sha256": manifest["schema_sha256"], "document_sources": {doc_id: manifest["documents"][0]["source_sha256"]},
        "gold_file_sha256": file_digest(Path(gold_path)), "retrieval_metadata_sha256": digest(metadata),
        "rankings_sha256": file_digest(Path(results_dir) / "rankings.jsonl"), "ks": list(ks), "by_mode": groups,
        "limitation": LIMITATION, "rq1_fully_answered": False})
    write_csv(Path(output_dir) / "records.csv", list(records[0]), records)
    metrics = [f"gold_string_hit_at_{k}" for k in ks]
    lines = ["# Gold-string retrieval diagnostic", "", LIMITATION, "",
             "This report does not claim evidence correctness or answer RQ1 in full.", "",
             "| Mode | Eligible units | " + " | ".join(metrics) + " |",
             "|---|---:|" + "---:|" * len(metrics)]
    for mode, group in groups.items():
        lines.append(f"| {mode} | {group['eligible_units']} | " + " | ".join(
            "—" if group[name] is None else f"{group[name]:.3f}" for name in metrics) + " |")
    (Path(output_dir) / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return Path(output_dir)


def score_ingestion_gold(manifest_path: Path, gold_path: Path, results_dir: Path, output_dir: Path) -> Path:
    from .ingestion import validated_ingestion_records
    manifest, document = single_manifest(manifest_path)
    metadata, methods = validated_ingestion_records(results_dir)
    if metadata["manifest_sha256"] != digest(manifest):
        raise ValueError("Ingestion benchmark belongs to a different manifest")
    gold = reference_rows(manifest, gold_path)
    records, by_route = [], defaultdict(list)
    for method in methods:
        available = method["status"] not in {"failed", "unavailable"}
        text = read_artifact(Path(results_dir) / method["artifact"]) if available and method["artifact"] else ""
        for field in manifest["schema"]["fields"]:
            name = field["field_name"]
            needles = reference_strings(gold.get((document["document_id"], name), {}))
            row = {"document_id": document["document_id"], "task": method["task"], "strategy": method["strategy"],
                "field_name": name, "status": method["status"], "effective_method": method["effective_method"],
                "gold_present": bool(needles), "method_available": available,
                "gold_string_present": any(literal_present(needle, text) for needle in needles) if needles and available else None}
            records.append(row)
            by_route[method["task"], method["strategy"]].append(row)
    groups = []
    for (task, strategy), rows in sorted(by_route.items()):
        checked = [row for row in rows if row["gold_string_present"] is not None]
        groups.append({"task": task, "strategy": strategy, "checked_gold_strings": len(checked),
            "literal_matches": sum(row["gold_string_present"] for row in checked), "effective_method": rows[0]["effective_method"]})
    _new(Path(output_dir))
    write_json(Path(output_dir) / "summary.json", {"version": 1, "reference_scope": "published_gold",
        "benchmark_metadata_sha256": digest(metadata), "gold_file_sha256": file_digest(Path(gold_path)),
        "groups": groups, "limitation": LIMITATION + " Most fields need not occur in every artefact type. "
            "These counts do not rank table/figure detection, structure, crops or reading order."})
    write_csv(Path(output_dir) / "records.csv", list(records[0]), records)
    write_csv(Path(output_dir) / "summary.csv", list(groups[0]), groups)
    return Path(output_dir)
