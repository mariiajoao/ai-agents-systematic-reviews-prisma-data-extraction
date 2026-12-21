"""
Pool already-scored PDFs offline; never rerun extraction or average accuracies.
"""

from __future__ import annotations

import statistics
from copy import deepcopy
from pathlib import Path

from .common import digest, file_digest, read_json, write_json
from .scoring import (SOURCES, _canonical_hash, _comparisons, _metrics, _review_metrics,
                      _write_csv, _write_report)


def aggregate_scores(scores_dirs: list[Path], output_dir: Path, *, bootstrap_samples=2000, seed=42) -> Path:
    if not scores_dirs or bootstrap_samples < 0:
        raise ValueError("Provide scored PDF directories and a nonnegative bootstrap budget")
    if Path(output_dir).exists():
        raise ValueError("Aggregate output already exists")
    summaries, records, sources, documents, configurations = [], [], {}, {}, []
    baseline_key = None
    for folder in map(Path, scores_dirs):
        summary = read_json(folder / "summary.json")
        if summary.get("records_sha256") != file_digest(folder / "records.json"):
            raise ValueError("Scored records changed or were produced before records snapshots; rescore that PDF")
        key = (summary["schema_sha256"], summary["label"], summary.get("reference_scope"),
               digest(summary.get("_evaluation", {}).get("code_sha256")))
        if baseline_key is not None and baseline_key != key:
            raise ValueError("Pool only the same schema, condition label, reference scope and scoring code")
        baseline_key = key
        current_sources = summary["document_sources"]
        if set(sources) & set(current_sources) or set(sources.values()) & set(current_sources.values()):
            raise ValueError("A PDF is repeated; documents must appear once per condition")
        current_records = read_json(folder / "records.json")
        fields = {row["field_name"] for row in current_records}
        expected = {(doc, field, source) for doc in current_sources for field in fields for source in SOURCES}
        keys = [(row["document_id"], row["field_name"], row["source"]) for row in current_records]
        if len(keys) != len(set(keys)) or set(keys) != expected or len(fields) != summary["fields_per_document"]:
            raise ValueError("Scored record set does not cover the document/field/source grid")
        sources.update(current_sources)
        documents.update(summary["metadata"]["documents"])
        records.extend(current_records)
        summaries.append(summary)
        configurations.append(summary["metadata"].get("run_config"))
    configuration = None
    if any(isinstance(config, dict) and config.get("configuration") in {"single_a", "dual", "dual_no_recovery"}
           for config in configurations):
        if not all(isinstance(config, dict) for config in configurations):
            raise ValueError("Cannot mix controlled runs with outputs having no configuration")
        fixed_keys = ("configuration", "model", "base_url", "environment", "code", "packages", "models", "planning_mode")
        controls = [{key: config.get(key) for key in fixed_keys} for config in configurations]
        if any(control != controls[0] for control in controls[1:]):
            raise ValueError("Controlled runs differ in model, environment, packages or code; do not pool them")
        configuration = deepcopy(configurations[0])
        configuration["documents"] = sorted([doc for config in configurations for doc in config.get("documents", [])
                                              if doc["document_id"] in sources], key=lambda doc: doc["document_id"])
        ids = [doc["document_id"] for doc in configuration["documents"]]
        if len(ids) != len(set(ids)) or set(ids) != set(sources):
            raise ValueError("Aggregated controls do not match the scored PDFs")
        if any(doc.get("source_sha256") != sources[doc["document_id"]] for doc in configuration["documents"]):
            raise ValueError("A controlled PDF identity differs from the scored source")
    result = deepcopy(summaries[0])
    result.update(documents_expected=len(sources), document_sources=sources,
                  gold_rows_expected=sum(s["gold_rows_expected"] for s in summaries),
                  gold_rows_provided=sum(s["gold_rows_provided"] for s in summaries),
                  gold_eligible_pairs=sum(s["gold_eligible_pairs"] for s in summaries),
                  metadata={"documents": documents, "run_config": configuration},
                  sources={source: _metrics([row for row in records if row["source"] == source],
                                            bootstrap_samples=bootstrap_samples, seed=seed) for source in SOURCES},
                  rq2=_comparisons(records, bootstrap_samples=bootstrap_samples, seed=seed),
                  human_review=_review_metrics(records), human_review_value_only=_review_metrics(records, value_only=True))
    reference = {(r["document_id"], r["field_name"]): r for r in records}
    result["gold_reference_sha256"] = _canonical_hash([
        {"document_id": key[0], "field_name": key[1], "gold_status": reference[key]["gold_status"],
         "gold_value": reference[key].get("gold_value") or "", "accepted_values": reference[key].get("accepted_values", [])}
        for key in sorted(reference)])
    for name in ("execution", "final_provenance_presence"):
        result[name] = {key: sum(s[name][key] for s in summaries) if isinstance(value, int) else value
                        for key, value in summaries[0][name].items()}
    result["fallback"] = {key: sum(s["fallback"][key] for s in summaries)
                          for key, value in summaries[0]["fallback"].items() if isinstance(value, int)}
    for name, numerator, denominator in (("agent_trigger_rate", "agent_triggered", "agent_decisions_recorded"),
        ("field_any_trigger_rate", "fields_any_triggered", "fields_with_recorded_decisions"),
        ("final_selected_fallback_rate", "final_selected_fallback", "final_values_available")):
        result["fallback"][name] = result["fallback"][numerator] / result["fallback"][denominator] if result["fallback"][denominator] else None
    categories = {}
    for summary in summaries:
        for category, count in summary["human_final_error_categories"]["counts"].items():
            categories[category] = categories.get(category, 0) + count
    result["human_final_error_categories"] = {**summaries[0]["human_final_error_categories"], "counts": categories,
        "incorrect_or_incomplete_assessed": sum(s["human_final_error_categories"]["incorrect_or_incomplete_assessed"] for s in summaries)}
    seconds = [d["timings"]["agents"]["total_seconds"] for d in documents.values()
               if d.get("execution_status") == "completed" and isinstance(((d.get("timings") or {}).get("agents") or {}).get("total_seconds"), (int, float))]
    result["timings"] = {**summaries[0]["timings"], "documents_measured": len(seconds),
                         "mean_seconds": statistics.mean(seconds) if seconds else None,
                         "median_seconds": statistics.median(seconds) if seconds else None}
    result["aggregation"] = {"inputs": [str(folder) for folder in scores_dirs], "code_sha256": file_digest(Path(__file__)),
                             "bootstrap_seed": seed, "bootstrap_samples": bootstrap_samples,
                             "protocol": "Pooled field records; document-cluster bootstrap. No extraction or PDF processing."}
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True)
    write_json(output_dir / "records.json", records)
    result["records_sha256"] = file_digest(output_dir / "records.json")
    write_json(output_dir / "summary.json", result)
    columns = ["document_id", "field_name", "source", "available", "status", "extracted_value", "gold_eligible",
               "gold_status", "gold_value", "normalized_exact", "value_score", "evidence_score", "location_score",
               "needs_human_review", "artifact_sha256"]
    _write_csv(output_dir / "records.csv", records, columns)
    for filename, key in (("per_field.csv", "field_name"), ("per_document.csv", "document_id")):
        rows = [{key: value, "source": source, **{name: metric for name, metric in _metrics(
                    [row for row in records if row[key] == value and row["source"] == source], bootstrap_samples=0, seed=seed).items()
                    if not isinstance(metric, dict)}} for value in sorted({row[key] for row in records}) for source in SOURCES]
        _write_csv(output_dir / filename, rows, list(rows[0]))
    _write_report(output_dir / "report.md", result)
    return output_dir
