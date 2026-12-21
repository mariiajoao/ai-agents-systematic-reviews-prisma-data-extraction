"""
Small, paired benchmark of the ingestion routes, with PDF-based human ratings.

No gold extraction values or model judges are used.
Importing/scoring this module needs only the standard library; executing extractors needs the app dependencies.
"""
from __future__ import annotations

import hashlib
import importlib
import json
import os
import re
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from unittest.mock import patch

from .common import digest, file_digest, load_manifest, read_csv, read_json, write_csv, write_json

TASKS = ("metadata", "sections", "text", "tables", "figures")
STRATEGIES = ("pymupdf4llm", "nemotron", "heuristic")
SCORES = ("correctness", "coverage", "structure")
COUNTS = ("reference_count", "matched_count", "false_positive_count")
OBSERVATION_COLUMNS = ["document_id", "task", "strategy", "source_sha256", "status", "artifact", "artifact_sha256",
                       "effective_method", *SCORES, *COUNTS, "notes"]
EFFECTIVE_METHODS = {
    "metadata": {"pymupdf4llm": "layout title + PDF-native fields",
                 "heuristic": "font/position title + PDF-native fields",
                 "nemotron": "PDF-native metadata (no Nemotron inference)"},
    "sections": {"pymupdf4llm": "layout heading classification",
                 "heuristic": "font/pattern heading heuristics",
                 "nemotron": "heuristic alias (no Nemotron inference)"},
    "text": {"pymupdf4llm": "layout + native/OCR page recovery",
             "heuristic": "PDF-native text + conservative cleaning",
             "nemotron": "detector regions + PDF-native page recovery"},
    "tables": {"pymupdf4llm": "layout regions + PyMuPDF table structure",
               "heuristic": "PyMuPDF table structure + caption/text heuristics",
               "nemotron": "detector regions + PyMuPDF table structure"},
    "figures": {"pymupdf4llm": "layout picture regions + nearby captions",
                "heuristic": "caption patterns + spatial crop/image fallback",
                "nemotron": "detector regions + nearby captions"},
}


def _path(value: str, manifest_path: Path) -> Path:
    path = Path(value)
    if path.is_absolute() or path.exists():
        return path.resolve()
    return (manifest_path.parent / path).resolve()


def _runtime_identity() -> dict:
    root = Path(__file__).resolve().parents[1]
    paths = [Path(__file__), root / "ingestion_pipeline/config.py",
             root / "ingestion_pipeline/run_ingestion_pipeline.py",
             *(root / "ingestion_pipeline/extractors").glob("*.py")]
    packages = {}
    for name in ("PyMuPDF", "pymupdf4llm", "torch", "Pillow", "pytesseract"):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            packages[name] = None
    model_source = Path(os.environ.get("NEMOTRON_SOURCE_PATH", str(root / "nemotron-page-elements-v3")))
    default_weights = model_source / "nemotron_page_elements_v3/weights.pth"
    weights = Path(os.environ.get("NEMOTRON_WEIGHTS_PATH", str(default_weights)))
    return {"python": sys.version, "code_sha256": {str(p.relative_to(root)): file_digest(p) for p in paths},
            "package_versions": packages,
            "nemotron_weights": {"path": str(weights), "sha256": file_digest(weights) if weights.is_file() else None}}


def _prepare_shared(pdf_path: Path, tasks: tuple, strategies: tuple) -> tuple[dict, dict]:
    """
    Run common front ends once; record their cost outside per-route timings.
    """
    import fitz
    resources, summary = {}, {}
    with fitz.open(pdf_path) as doc:
        if "pymupdf4llm" in strategies:
            started = time.perf_counter()
            try:
                from ingestion_pipeline.extractors.layout import document_layout
                resources["layout"] = document_layout(doc)
                summary["layout"] = {"available": True}
            except Exception as exc:
                summary["layout"] = {"available": False, "error": str(exc)}
            summary["layout"]["seconds"] = time.perf_counter() - started
        if "nemotron" in strategies and set(tasks).intersection(("text", "tables", "figures")):
            started = time.perf_counter()
            try:
                from ingestion_pipeline.extractors.nemotron_integration import NemotronManager
                manager = NemotronManager(render_dpi=150)
                available = manager.load_model()
                load_seconds = time.perf_counter() - started
                if not available:
                    raise RuntimeError(manager.load_error or "Nemotron model unavailable")
                started_inference = time.perf_counter()
                detections = manager.infer_document(doc)
                # Every route sees exactly these detections for the same verified PDF.
                manager.infer_document = lambda _doc: detections
                resources["manager"] = manager
                summary["nemotron"] = {"available": True, "load_seconds": load_seconds,
                                       "inference_seconds": time.perf_counter() - started_inference,
                                       "page_errors": dict(manager.page_errors)}
            except Exception as exc:
                summary["nemotron"] = {"available": False, "error": str(exc)}
            summary["nemotron"]["seconds"] = time.perf_counter() - started
    return resources, summary


def _extractor(task: str, pdf_path: Path, output: Path, manager=None):
    singular = {"sections": "section", "tables": "table", "figures": "figure"}.get(task, task)
    module = importlib.import_module("ingestion_pipeline.extractors." + singular + "_extractor")
    cls = getattr(module, singular.title() + "Extractor")
    kwargs = {"nemotron_manager": manager} if task in ("tables", "figures") else {}
    return cls(pdf_path, output, **kwargs)


def _persist(result, output: Path) -> str:
    if isinstance(result, str):
        artifact = output / "text.txt"
        artifact.write_text(result, encoding="utf-8")
    else:
        cleaned = [] if isinstance(result, list) else result
        if isinstance(result, list):
            for i, original in enumerate(result, 1):
                item = dict(original)
                image = item.pop("img_obj", None)
                if image is not None:
                    image_path = output / "images" / f"{i:03d}.png"
                    image_path.parent.mkdir(parents=True, exist_ok=True)
                    image.save(str(image_path), "PNG")
                    item["image_path"] = str(image_path.relative_to(output))
                cleaned.append(item)
        artifact = output / "result.json"
        write_json(artifact, cleaned)
    return str(artifact)


def _summary(result, pages: int) -> dict:
    if isinstance(result, str):
        found = sorted({int(n) for n in re.findall(r"=== Page (\d+) ===", result)})
        return {"characters": len(result), "marked_pages": found, "pdf_pages": pages,
                "missing_page_markers": sorted(set(range(1, pages + 1)) - set(found))}
    if isinstance(result, list):
        return {"items": len(result), "pages": sorted({item.get("page", item.get("start_page"))
                for item in result if item.get("page", item.get("start_page")) is not None})}
    return {"nonempty_keys": sorted(k for k, value in (result or {}).items() if value is not None)}


def _combine(task, results, extractor, doc):
    """
    Replay the real routing/dedup functions without repeating front ends.
    """
    from ingestion_pipeline.run_ingestion_pipeline import run_fallback_chain, run_multi_collect
    for name, result in results.items():
        setattr(extractor, "extract_" + name, lambda _doc, value=result: value)
    for name in set(STRATEGIES) - set(results):
        setattr(extractor, "extract_" + name, lambda _doc: None)
    if task in ("tables", "figures"):
        result, counts = run_multi_collect(task, extractor, doc)
        return result, {"mode": "multi_collect", "raw_counts_by_slot": counts,
                        "accepted_by_slot": {slot: sum(item.get("merge_slot") == slot for item in result)
                                             for slot in ("primary", "secondary", "tertiary")}}
    result, selected = run_fallback_chain(task, extractor, doc)
    return result, {"mode": "fallback_chain", "selected_strategy": selected}


def run_ingestion_benchmark(manifest_path: Path, output_dir: Path, *, tasks=TASKS,
                            strategies=STRATEGIES, include_combined: bool = True,
                            dry_run: bool = False, extractor_factory=None) -> Path | dict:
    """
    Compare all chosen routes on exactly the same preselected source PDFs.

    This is a content/structure pilot, not a downstream extraction ablation.
    Direct calls bypass the outer fallback chain; internal recovery is retained and labelled.
    combined replays the implementation's real routing rules.
    """
    manifest_path, output_dir = Path(manifest_path), Path(output_dir)
    manifest = load_manifest(manifest_path)
    tasks, strategies = tuple(tasks), tuple(strategies)
    if not tasks or len(set(tasks)) != len(tasks) or not set(tasks).issubset(TASKS):
        raise ValueError(f"Tasks must be unique members of {TASKS}")
    if not strategies or len(set(strategies)) != len(strategies) or not set(strategies).issubset(STRATEGIES):
        raise ValueError(f"Strategies must be unique members of {STRATEGIES}")
    if include_combined and set(strategies) != set(STRATEGIES):
        raise ValueError("Combined production routing requires all three strategies")
    if output_dir.exists():
        raise ValueError("Benchmark output already exists; choose a new directory")
    documents = []
    for original in manifest["documents"]:
        pdf = _path(original["pdf"], manifest_path)
        paper = _path(original["paper_dir"], manifest_path)
        if output_dir.resolve().is_relative_to(paper):
            raise ValueError("Benchmark outputs must stay outside existing document artefacts")
        if file_digest(pdf) != original["source_sha256"]:
            raise ValueError(f"PDF identity changed: {original['document_id']}")
        documents.append((original, pdf))
    if dry_run:
        return {"status": "dry_run", "documents": [doc["document_id"] for doc, _ in documents],
                "tasks": list(tasks), "strategies": list(strategies), "combined": include_combined,
                "output": str(output_dir), "model_judge": False, "downloads": False}
    import fitz
    from ingestion_pipeline.config import STRATEGY_ROUTING, STRATEGY_ENABLED
    output_dir.mkdir(parents=True)
    metadata = {"version": 1, "manifest_sha256": digest(manifest), "schema_sha256": manifest["schema_sha256"],
                "manifest_path": str(manifest_path.resolve()),
                "manifest": manifest, "tasks": list(tasks), "strategies": list(strategies),
                "include_combined": include_combined, "strategy_routing": STRATEGY_ROUTING,
                "strategy_enabled": STRATEGY_ENABLED, "runtime": _runtime_identity(),
                "started_at": datetime.now(timezone.utc).isoformat(), "status": "running", "shared": {},
                "timing_protocol": "Front ends shared once per PDF; route seconds exclude that shared cost. "
                    "Combined seconds measure routing replay only. Not a cold end-to-end speed ranking.",
                "rating_rubric": {"correctness": "0 wrong; .5 mixed/minor substantive errors; 1 faithful to PDF",
                    "coverage": "0 important content missing; .5 partial; 1 all predeclared reference items covered",
                    "structure": "0 unusable; .5 repair needed; 1 usable reading order/locations/cells/crops"},
                "warning": "Counts and nonempty outputs are diagnostics, not accuracy. Native metadata and "
                    "heuristic aliases are not independent Nemotron algorithms."}
    write_json(output_dir / "metadata.json", metadata)
    observations = []
    try:
        with (output_dir / "results.jsonl").open("w", encoding="utf-8") as stream:
            for original, pdf in documents:
                resources, shared = ({}, {}) if extractor_factory else _prepare_shared(pdf, tasks, strategies)
                metadata["shared"][original["document_id"]] = shared
                doc_key = hashlib.sha256(original["document_id"].encode()).hexdigest()[:16]
                with fitz.open(pdf) as doc:
                    for task in tasks:
                        values, records = {}, []
                        for strategy in (*strategies, *(("combined",) if include_combined else ())):
                            directory = output_dir / "documents" / doc_key / task / strategy
                            directory.mkdir(parents=True)
                            record = {"document_id": original["document_id"], "source_sha256": original["source_sha256"],
                                      "task": task, "strategy": strategy, "status": "failed",
                                      "effective_method": EFFECTIVE_METHODS[task].get(strategy, "production routing replay"),
                                      "artifact": "", "warnings": [], "errors": []}
                            started = time.perf_counter()
                            try:
                                if strategy == "pymupdf4llm" and shared.get("layout", {}).get("available") is False:
                                    raise ImportError(shared["layout"]["error"])
                                if strategy == "nemotron" and task in ("text", "tables", "figures") and shared.get("nemotron", {}).get("available") is False:
                                    raise ImportError(shared["nemotron"]["error"])
                                extractor = (extractor_factory or _extractor)(task, pdf, directory, resources.get("manager"))
                                with fitz.open(pdf) as method_doc:
                                    if "layout" in resources:
                                        method_doc._pipeline_layout = resources["layout"]
                                    if strategy == "combined":
                                        result, routing = _combine(task, values, extractor, method_doc)
                                        record["routing"] = routing
                                        record["unavailable_strategies"] = [r["strategy"] for r in records
                                                                            if r["status"] in ("unavailable", "failed")]
                                    elif strategy == "nemotron" and task == "text" and resources.get("manager"):
                                        import ingestion_pipeline.extractors.nemotron_integration as integration
                                        with patch.object(integration, "NemotronManager", return_value=resources["manager"]):
                                            result = extractor.extract_nemotron(method_doc)
                                    else:
                                        result = getattr(extractor, "extract_" + strategy)(method_doc)
                                record.update(status="completed" if result else "empty",
                                              summary=_summary(result, len(doc)))
                                record["artifact"] = str(Path(_persist(result, directory)).relative_to(output_dir))
                                record["artifact_sha256"] = file_digest(output_dir / record["artifact"])
                                record["artifact_files"] = {str(p.relative_to(output_dir)): file_digest(p)
                                                           for p in directory.rglob("*") if p.is_file()}
                                record["warnings"] = list(getattr(extractor, "warnings", []))
                                record["errors"] = list(getattr(extractor, "errors", []))
                                record["page_quality"] = getattr(extractor, "page_quality", {})
                                if record["errors"] or (strategy == "nemotron" and task in ("text", "tables", "figures") and shared.get("nemotron", {}).get("page_errors")):
                                    record["status"] = "partial"
                                values[strategy] = result
                            except ImportError as exc:
                                record.update(status="unavailable", error=str(exc))
                            except Exception as exc:
                                record.update(status="failed", error=str(exc))
                            record["seconds"] = time.perf_counter() - started
                            records.append(record)
                            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
                            stream.flush()
                            observations.append({key: record.get(key, "") for key in OBSERVATION_COLUMNS})
                if file_digest(pdf) != original["source_sha256"]:
                    raise ValueError(f"PDF changed during benchmark: {original['document_id']}")
        metadata["status"] = "completed_with_unavailable_methods" if any(
            row["status"] in ("unavailable", "failed") for row in observations) else "completed"
    except BaseException:
        metadata["status"] = "interrupted_or_failed"
        raise
    finally:
        write_csv(output_dir / "observations.csv", OBSERVATION_COLUMNS, observations)
        metadata["finished_at"] = datetime.now(timezone.utc).isoformat()
        if (output_dir / "results.jsonl").is_file():
            metadata["results_sha256"] = file_digest(output_dir / "results.jsonl")
        write_json(output_dir / "metadata.json", metadata)
    return output_dir


def validated_ingestion_records(results_dir: Path) -> tuple[dict, list[dict]]:
    """
    Validate saved benchmark identities for both manual scores and gold proxies.
    """
    results_dir = Path(results_dir)
    metadata = read_json(results_dir / "metadata.json")
    if metadata.get("version") != 1 or metadata.get("manifest_sha256") != digest(metadata.get("manifest")):
        raise ValueError("Benchmark metadata identity is invalid")
    if metadata.get("status") not in ("completed", "completed_with_unavailable_methods"):
        raise ValueError("Benchmark did not finish; do not score a truncated comparison")
    if metadata.get("results_sha256") != file_digest(results_dir / "results.jsonl"):
        raise ValueError("Benchmark result records changed after execution")
    source_documents = {doc["document_id"]: doc for doc in metadata["manifest"]["documents"]}
    for doc in source_documents.values():
        pdf = _path(doc["pdf"], Path(metadata.get("manifest_path", results_dir / "manifest.json")))
        if file_digest(pdf) != doc["source_sha256"]:
            raise ValueError(f"Reference PDF changed before ingestion scoring: {doc['document_id']}")
    records = [json.loads(line) for line in (results_dir / "results.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    by_key = {(r["document_id"], r["task"], r["strategy"]): r for r in records}
    if len(records) != len(by_key):
        raise ValueError("Duplicate benchmark cases")
    expected = {(doc["document_id"], task, strategy) for doc in metadata["manifest"]["documents"]
                for task in metadata["tasks"] for strategy in
                (*metadata["strategies"], *(("combined",) if metadata["include_combined"] else ()))}
    if set(by_key) != expected:
        raise ValueError("Benchmark case set differs from the preselected comparison")
    for record in records:
        if record["source_sha256"] != source_documents[record["document_id"]]["source_sha256"]:
            raise ValueError("Benchmark record refers to a different PDF")
        if record.get("artifact"):
            artifact = (results_dir / record["artifact"]).resolve()
            if not artifact.is_relative_to(results_dir.resolve()) or file_digest(artifact) != record.get("artifact_sha256"):
                raise ValueError("Benchmark artifact changed or escaped the result directory")
        for filename, expected_hash in record.get("artifact_files", {}).items():
            artifact = (results_dir / filename).resolve()
            if not artifact.is_relative_to(results_dir.resolve()) or file_digest(artifact) != expected_hash:
                raise ValueError("Benchmark artifact changed or escaped the result directory")
    return metadata, records


def score_ingestion(results_dir: Path, ratings_path: Path, output_dir: Path) -> Path:
    """
    Summarise manual PDF comparisons, retaining unjudged/unavailable cases.
    """
    results_dir, ratings_path, output_dir = map(Path, (results_dir, ratings_path, output_dir))
    metadata, records = validated_ingestion_records(results_dir)
    if output_dir.exists():
        raise ValueError("Score output already exists")
    by_key = {(r["document_id"], r["task"], r["strategy"]): r for r in records}
    ratings, seen = {}, set()
    reference_counts = {}
    for row in read_csv(ratings_path):
        key = row["document_id"], row["task"], row["strategy"]
        if key in seen or key not in by_key:
            raise ValueError(f"Duplicate or unknown rating: {key}")
        seen.add(key)
        if row.get("source_sha256") != by_key[key]["source_sha256"]:
            raise ValueError(f"Rating PDF identity differs: {key}")
        if any(row.get(name, "") != by_key[key].get(name, "") for name in ("artifact", "artifact_sha256")):
            raise ValueError(f"Rating artifact identity differs: {key}")
        rating = {name: None if not row.get(name, "").strip() else float(row[name]) for name in SCORES}
        if any(value is not None and value not in (0, .5, 1) for value in rating.values()):
            raise ValueError(f"Ratings must be blank, 0, .5 or 1: {key}")
        if by_key[key]["status"] in ("unavailable", "failed") and any(value is not None for value in rating.values()):
            raise ValueError(f"Unavailable/failed method cannot receive content accuracy ratings: {key}")
        counts = {name: None if not row.get(name, "").strip() else int(row[name]) for name in COUNTS}
        if any(value is not None and value < 0 for value in counts.values()):
            raise ValueError(f"Counts must be nonnegative: {key}")
        if any(value is not None for value in counts.values()) and any(value is None for value in counts.values()):
            raise ValueError(f"Fill all three detection counts or leave all blank: {key}")
        if counts["reference_count"] is not None and counts["matched_count"] > counts["reference_count"]:
            raise ValueError(f"Matched count exceeds reference count: {key}")
        if by_key[key]["status"] in ("unavailable", "failed") and counts["reference_count"] is not None:
            raise ValueError(f"Unavailable/failed method cannot receive detection ratings: {key}")
        if counts["reference_count"] is not None:
            scope = key[:2]
            if scope in reference_counts and reference_counts[scope] != counts["reference_count"]:
                raise ValueError(f"Reference counts must match across routes for the same PDF/task: {scope}")
            reference_counts[scope] = counts["reference_count"]
        ratings[key] = {**rating, **counts, "notes": row.get("notes", "")}
    groups, paired = defaultdict(list), []
    for key, record in by_key.items():
        row = {**record, **ratings.get(key, {name: None for name in (*SCORES, *COUNTS)}),
               "rated": all(ratings.get(key, {}).get(name) is not None for name in SCORES)}
        paired.append(row)
        groups[record["task"], record["strategy"]].append(row)
    summaries = []
    for (task, strategy), rows in sorted(groups.items()):
        counts = {status: sum(r["status"] == status for r in rows) for status in sorted({r["status"] for r in rows})}
        item = {"task": task, "strategy": strategy, "cases": len(rows), "fully_rated": sum(r["rated"] for r in rows),
                "status_counts": counts, "effective_method": rows[0]["effective_method"]}
        for name in SCORES:
            observed = [r[name] for r in rows if r[name] is not None]
            item[name + "_rated"] = len(observed)
            item[name + "_mean"] = sum(observed) / len(observed) if observed else None
        observed = [r for r in rows if r["reference_count"] is not None]
        matched = sum(r["matched_count"] for r in observed)
        reference = sum(r["reference_count"] for r in observed)
        false_positive = sum(r["false_positive_count"] for r in observed)
        item.update(detection_rated=len(observed), detection_precision=matched / (matched + false_positive) if matched + false_positive else None,
                    detection_recall=matched / reference if reference else None)
        summaries.append(item)
    report = {"manifest_sha256": metadata["manifest_sha256"], "benchmark_metadata_sha256": digest(metadata),
              "ratings_sha256": file_digest(ratings_path), "cases": len(records),
              "fully_rated": sum(r["rated"] for r in paired), "groups": summaries,
              "limitation": "Descriptive pilot on paired PDFs. Missing ratings are not successes; "
                  "means with different rated document sets cannot establish a best method. "
                  "Combined timings include routing replay only, not front-end extraction."}
    output_dir.mkdir(parents=True)
    write_json(output_dir / "summary.json", report)
    write_json(output_dir / "cases.json", paired)
    write_csv(output_dir / "summary.csv", ["task", "strategy", "effective_method", "cases", "fully_rated",
              *(name + suffix for name in SCORES for suffix in ("_rated", "_mean")),
              "detection_rated", "detection_precision", "detection_recall"], summaries)
    lines = ["# Ingestion pilot", "", report["limitation"], "", "| Task | Route | Rated/cases | Correctness | Coverage | Structure |",
             "|---|---|---:|---:|---:|---:|"]
    for row in summaries:
        values = ["—" if row[name + "_mean"] is None else f"{row[name + '_mean']:.3f}" for name in SCORES]
        lines.append(f"| {row['task']} | {row['strategy']} | {row['fully_rated']}/{row['cases']} | " + " | ".join(values) + " |")
    (output_dir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return output_dir
