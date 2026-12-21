"""
Controlled, annotation-based retrieval evaluation; no LLM judge or gold queries.

The retrieval unit is one ranked seed and its individually located neighbours.
Metrics measure normalized literal evidence hits, not semantic recall or precision.
"""
from __future__ import annotations

import csv
import hashlib
import json
import re
import sys
import time
import unicodedata
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable

MODES = ("dense_only", "lexical_only", "hybrid")

# These ablations use existing Retriever options; production defaults are intact.
VARIANTS = {
    "hybrid_no_lexical_reserve": {"lexical_reserve_per_query": 0, "lexical_reserve_max_items": 0},
    "hybrid_no_neighbours": {"neighbour_chunks": 0},
}
AGENTS = ("A", "B")


def _hash(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                    ensure_ascii=False).encode("utf-8")).hexdigest()


def _read(path: Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _write(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _new_output(path: Path) -> None:
    path = Path(path)
    if path.exists() and any(path.iterdir()):
        raise ValueError(f"Output directory is not empty: {path}; use a new directory.")
    path.mkdir(parents=True, exist_ok=True)


def _manifest(path: Path) -> tuple[dict, list[str]]:
    value = _read(path)
    if value.get("version") != 1:
        raise ValueError("Unsupported evaluation manifest version.")
    schema = value.get("schema")
    if not isinstance(schema, dict) or value.get("schema_sha256") != _hash(schema):
        raise ValueError("Manifest schema snapshot/hash is missing or inconsistent.")
    fields = [item.get("field_name") for item in schema.get("fields", [])]
    if not fields or any(not isinstance(f, str) or not f.strip() for f in fields) or len(fields) != len(set(fields)):
        raise ValueError("Schema field names must be nonempty and unique.")
    documents = value.get("documents", [])
    ids = [doc.get("document_id") for doc in documents]
    if not ids or any(not isinstance(i, str) or not i for i in ids) or len(ids) != len(set(ids)):
        raise ValueError("Manifest document identities must be nonempty and unique.")
    for doc in documents:
        if not re.fullmatch(r"[0-9a-f]{64}", str(doc.get("source_sha256", ""))):
            raise ValueError(f"Missing SHA256 source identity for {doc['document_id']}.")
    return value, fields


def _path(value: str, manifest_path: Path) -> Path:
    """
    Manifest paths are relative to the project working directory.
    """
    return Path(value).expanduser().resolve()


def _portable_path(path: Path) -> str:
    """
    Keep project paths usable on the host and in a mounted Docker workspace.
    """
    resolved = Path(path).resolve()
    try:
        return str(resolved.relative_to(Path.cwd().resolve()))
    except ValueError:
        return str(resolved)


def _validate_plans(plans: dict, fields: list[str], document_id: str) -> None:
    if set(plans) != set(fields):
        raise ValueError(f"Frozen queries for {document_id} do not cover exactly the schema fields.")
    for field in fields:
        entry = plans[field]
        if entry.get("field_name") != field:
            raise ValueError(f"Query field identity mismatch: {document_id}/{field}.")
        for agent in AGENTS:
            plan = entry.get("plans", {}).get(agent, {})
            queries = plan.get("queries")
            if (plan.get("field_name") != field or plan.get("agent_id") != agent
                    or not isinstance(queries, list) or not queries
                    or any(not isinstance(q, str) or not q.strip() for q in queries)):
                raise ValueError(f"Missing complete {agent} query plan for {document_id}/{field}; "
                                 "finish a dual reference run first. Queries are never invented from annotations.")


def freeze_queries(manifest_path: Path, run_dir: Path, output_dir: Path) -> Path:
    """
    Freeze complete, persisted A/B query plans from one existing reference run.
    """
    manifest_path, run_dir, output_dir = map(Path, (manifest_path, run_dir, output_dir))
    manifest, fields = _manifest(manifest_path)
    run_schema_path = run_dir / "schema_used.json"
    if not run_schema_path.is_file() or _hash(_read(run_schema_path)) != manifest["schema_sha256"]:
        raise ValueError("Reference run schema differs from the evaluation manifest.")
    sources = defaultdict(list)
    for source in sorted(run_dir.glob("*/source_document.json")):
        identity = _read(source)
        sources[identity.get("source_sha256")].append(source.parent)
    frozen = []
    prepared = []
    for document in manifest["documents"]:
        matches = sources.get(document["source_sha256"], [])
        if len(matches) != 1:
            raise ValueError(f"Expected one reference output for {document['document_id']}; found {len(matches)}.")
        plans = {}
        for path in sorted((matches[0] / "fields").glob("*/query_plans.json")):
            values = _read(path)
            if not isinstance(values, dict) or set(values).intersection(plans):
                raise ValueError(f"Duplicate or malformed reference query plans: {path}.")
            plans.update(values)
        _validate_plans(plans, fields, document["document_id"])
        filename = "documents/" + hashlib.sha256(document["document_id"].encode()).hexdigest()[:20] + ".json"
        frozen.append({"document_id": document["document_id"], "source_sha256": document["source_sha256"],
                       "query_plans": filename, "query_sha256": _hash(plans)})
        prepared.append((filename, plans))
    _new_output(output_dir)
    for filename, plans in prepared:
        _write(output_dir / filename, plans)
    _write(output_dir / "queries_manifest.json", {
        "version": 1, "manifest_sha256": _hash(manifest), "schema_sha256": manifest["schema_sha256"],
        "reference_run": str(run_dir.resolve()), "documents": frozen,
        "protocol": "Persisted field-specific A/B plans, frozen before evidence scoring; no annotations used as queries.",
    })
    return output_dir


def _queries(manifest: dict, fields: list[str], queries_dir: Path) -> tuple[dict, dict]:
    index = _read(Path(queries_dir) / "queries_manifest.json")
    if (index.get("version") != 1 or index.get("manifest_sha256") != _hash(manifest)
            or index.get("schema_sha256") != manifest["schema_sha256"]):
        raise ValueError("Frozen queries were prepared for a different manifest/schema.")
    records = index.get("documents", [])
    ids = [item.get("document_id") for item in records]
    expected = {doc["document_id"]: doc for doc in manifest["documents"]}
    if len(ids) != len(set(ids)) or set(ids) != set(expected):
        raise ValueError("Frozen query document set does not match the manifest.")
    all_plans = {}
    for item in records:
        doc_id = item["document_id"]
        if item.get("source_sha256") != expected[doc_id]["source_sha256"]:
            raise ValueError(f"Frozen query source identity mismatch: {doc_id}.")
        plan_path = (Path(queries_dir) / item["query_plans"]).resolve()
        if not plan_path.is_relative_to(Path(queries_dir).resolve()):
            raise ValueError("Frozen plan paths must stay inside the queries directory.")
        plans = _read(plan_path)
        if _hash(plans) != item.get("query_sha256"):
            raise ValueError(f"Frozen query plans changed after freezing: {doc_id}.")
        _validate_plans(plans, fields, doc_id)
        all_plans[doc_id] = plans
    return index, all_plans


def _index_identity(paper_dir: Path, source_sha256: str) -> dict:
    value = _read(paper_dir / "manifest.json")
    document = value.get("document", {})
    if document.get("source_sha256", document.get("sha256")) != source_sha256:
        raise ValueError(f"Indexed PDF differs from the evaluation manifest: {paper_dir}.")
    pipeline, index = value.get("pipeline", {}), value.get("rag_pipeline", {})
    if not pipeline.get("generation") or not index.get("input_fingerprint") or not index.get("collection"):
        raise ValueError(f"A verified published index is required: {paper_dir}.")
    return {"source_sha256": source_sha256, "generation": pipeline["generation"],
            "input_fingerprint": index["input_fingerprint"], "collection": index["collection"],
            "manifest_sha256": _hash(value), "rag_pipeline": index}


def _runtime_identity() -> dict:
    """
    Record evaluation/retrieval code and installed versions without importing models.
    """
    from importlib.metadata import PackageNotFoundError, version
    root = Path(__file__).resolve().parents[1]
    code = {}
    for relative in ("evaluation/retrieval.py", "rag_pipeline/config.py", "rag_pipeline/rag/retriever.py",
                     "rag_pipeline/rag/embedder.py", "rag_pipeline/contracts.py"):
        path = root / relative
        if path.is_file():
            code[relative] = hashlib.sha256(path.read_bytes()).hexdigest()
    packages = {}
    for package in ("chromadb", "sentence-transformers", "torch", "transformers"):
        try:
            packages[package] = version(package)
        except PackageNotFoundError:
            packages[package] = None
    return {"python": sys.version, "package_versions": packages, "code_sha256": code}


def _label_configs(base: dict, labels: Iterable[str], top_k: int) -> dict:
    """
    Only the named, predefined option differs from the hybrid baseline.
    """
    return {label: {**base, "mode": label if label in MODES else "hybrid", "top_k": top_k,
                    **VARIANTS.get(label, {})} for label in labels}


def run_retrieval(manifest_path: Path, queries_dir: Path, output_dir: Path, *, top_k: int = 10,
                  modes: Iterable[str] = MODES, variants: Iterable[str] = (),
                  retriever_factory: Callable | None = None) -> Path:
    """
    Replay frozen plans, changing mode or one predefined hybrid mechanism.

    No content-type filter is applied: this is a controlled initial-retrieval comparison, not an evaluation of agent recovery or different adaptive budgets.
    Importing/scoring this module does not load Chroma, sentence-transformers or LLMs.
    """
    manifest_path, queries_dir, output_dir = map(Path, (manifest_path, queries_dir, output_dir))
    manifest, fields = _manifest(manifest_path)
    queries_index, plans = _queries(manifest, fields, queries_dir)
    modes = tuple(modes)
    if not modes or len(set(modes)) != len(modes) or any(mode not in MODES for mode in modes):
        raise ValueError(f"Retrieval modes must be unique members of {MODES}.")
    variants = tuple(variants)
    if len(set(variants)) != len(variants) or any(variant not in VARIANTS for variant in variants):
        raise ValueError(f"Retrieval variants must be unique members of {tuple(VARIANTS)}.")
    if variants and "hybrid" not in modes:
        raise ValueError("Hybrid variants require the hybrid baseline in the same replay.")
    labels = modes + variants
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1:
        raise ValueError("top_k must be a positive integer.")
    from rag_pipeline.config import EMBEDDING_CONFIG, CHROMA_CONFIG, RETRIEVAL_CONFIG
    configurations = _label_configs(RETRIEVAL_CONFIG, labels, top_k)
    if retriever_factory is None:
        from rag_pipeline.rag.retriever import Retriever
        retriever_factory = Retriever
    identities = {}
    for doc in manifest["documents"]:
        identities[doc["document_id"]] = _index_identity(_path(doc["paper_dir"], manifest_path), doc["source_sha256"])
    _new_output(output_dir)
    metadata = {"version": 1, "manifest_sha256": _hash(manifest), "schema_sha256": manifest["schema_sha256"],
                "queries_manifest_sha256": _hash(queries_index), "queries_dir": _portable_path(queries_dir),
                "modes": list(labels), "base_modes": list(modes), "variants": list(variants),
                "label_configs": configurations, "agents": list(AGENTS), "top_k": top_k, "index_identities": identities,
                "embedding_config": EMBEDDING_CONFIG, "chroma_config": CHROMA_CONFIG,
                "retrieval_config": RETRIEVAL_CONFIG, "started_at": datetime.now(timezone.utc).isoformat(),
                "runtime": _runtime_identity(),
                "protocol": "Same frozen A/B plans, indexes and seed top_k. Named hybrid ablations change only their "
                            "recorded options. Neighbour ablation changes evidence-context volume, not ranking seed budget. "
                            "Initial retrieval only; no downstream extraction evaluated.",
                "status": "running", "calls": []}
    _write(output_dir / "metadata.json", metadata)
    try:
        with (output_dir / "rankings.jsonl").open("w", encoding="utf-8") as stream:
            for doc in manifest["documents"]:
                doc_id, paper_dir = doc["document_id"], _path(doc["paper_dir"], manifest_path)
                for mode in labels:
                    started = time.perf_counter()
                    retriever = retriever_factory(paper_output_dir=paper_dir, embedding_config=dict(EMBEDDING_CONFIG),
                                                  chroma_config=dict(CHROMA_CONFIG),
                                                  retrieval_config=dict(configurations[mode]),
                                                  cache_config={"enabled": False})
                    metadata["calls"].append({"document_id": doc_id, "mode": mode, "stage": "initialization",
                                              "seconds": time.perf_counter() - started})
                    for field in fields:
                        for agent in AGENTS:
                            started = time.perf_counter()
                            items = retriever.retrieve_multi(plans[doc_id][field]["plans"][agent]["queries"],
                                                             top_k=top_k, content_type=None, section_filter=None)
                            if not isinstance(items, list) or len(items) > top_k:
                                raise ValueError("Retriever returned an invalid ranking length.")
                            metadata["calls"].append({"document_id": doc_id, "field_name": field, "agent": agent,
                                                      "mode": mode, "stage": "retrieval", "count": len(items),
                                                      "returned_seed_characters": sum(len(str(item.get("text", ""))) for item in items),
                                                      "returned_window_characters": sum(len(str(part.get("text", "")))
                                                          for item in items for part in item.get("evidence_window") or []
                                                          if isinstance(part, dict)),
                                                      "seconds": time.perf_counter() - started})
                            for rank, item in enumerate(items, 1):
                                record = {"document_id": doc_id, "field_name": field, "agent": agent, "mode": mode,
                                          "rank": rank, "chunk_id": item.get("id"), "text": item.get("text", ""),
                                          "location": item.get("metadata") or item.get("location") or {},
                                          "evidence_window": item.get("evidence_window") or [],
                                          "score": item.get("score"), "retrieval_score": item.get("retrieval_score"),
                                          "lexical_reserve": bool(item.get("lexical_reserve"))}
                                stream.write(json.dumps(record, ensure_ascii=False) + "\n")
                    if _index_identity(paper_dir, doc["source_sha256"]) != identities[doc_id]:
                        raise ValueError(f"Index generation changed during retrieval: {doc_id}.")
                    del retriever
        metadata["status"] = "completed"
    except Exception as exc:
        metadata.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        metadata["finished_at"] = datetime.now(timezone.utc).isoformat()
        _write(output_dir / "metadata.json", metadata)
    return output_dir


def normalize_literal(value: str) -> str:
    """
    Whitespace/Unicode/dash normalization only; no OCR guesses or paraphrases.
    """
    value = unicodedata.normalize("NFKC", str(value)).replace("\u00ad", "")
    value = re.sub(r"[\u2010-\u2015\u2212]", "-", value)
    value = re.sub(r"\s*-\s*", "-", value)
    return " ".join(value.split()).casefold()


def _annotations(path: Path, manifest: dict, fields: list[str]) -> dict:
    expected_docs = {doc["document_id"] for doc in manifest["documents"]}
    groups = defaultdict(lambda: defaultdict(list))
    identifiers, signatures = set(), {}
    with Path(path).open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        required = {"document_id", "field_name", "evidence_id", "group_id", "quote", "page", "source_file", "notes"}
        if not reader.fieldnames or not required.issubset(reader.fieldnames):
            raise ValueError(f"Evidence CSV requires columns: {', '.join(sorted(required))}.")
        for line, raw in enumerate(reader, 2):
            row = {key: str(raw.get(key) or "").strip() for key in required}
            if not any(row.values()):
                continue
            key = (row["document_id"], row["field_name"])
            if key[0] not in expected_docs or key[1] not in fields:
                raise ValueError(f"Unknown evidence document/field at CSV line {line}: {key}.")
            if not row["quote"]:
                continue  # Empty template rows remain unannotated, never successful.
            if not row["evidence_id"] or not row["group_id"]:
                raise ValueError(f"Evidence/group identities are required at CSV line {line}.")
            identity = (*key, row["evidence_id"])
            if identity in identifiers:
                raise ValueError(f"Duplicate evidence_id at CSV line {line}: {identity}.")
            identifiers.add(identity)
            if row["page"]:
                if not row["page"].isdigit() or int(row["page"]) < 1:
                    raise ValueError(f"PDF page must be a positive 1-based integer at CSV line {line}.")
                row["page"] = int(row["page"])
            else:
                row["page"] = None
            signature = (*key, normalize_literal(row["quote"]), row["page"], row["source_file"])
            if signature in signatures:
                raise ValueError(f"Duplicate/contradictory evidence annotation at CSV line {line}.")
            signatures[signature] = row["group_id"]
            groups[key][row["group_id"]].append(row)
    return dict(groups)


def _source_match(expected: str, actual: Any) -> bool:
    if not expected:
        return True
    wanted = expected.replace("\\", "/").rstrip("/")
    found = str(actual or "").replace("\\", "/").rstrip("/")
    return found == wanted or (not wanted.startswith("/") and found.endswith("/" + wanted))


def _matches(annotation: dict, record: dict) -> bool:
    units = [(record.get("text", ""), record.get("location") or {})]

    # Never search a concatenated evidence window under the seed's location.
    for part in record.get("evidence_window") or []:
        if isinstance(part, dict) and isinstance(part.get("location"), dict):
            units.append((part.get("text", ""), part["location"]))
    for text, location in units:
        if annotation["page"] is not None:
            try:
                if int(location.get("page")) != annotation["page"]:
                    continue
            except (ValueError, TypeError):
                continue
        if not _source_match(annotation["source_file"], location.get("source_file")):
            continue
        if normalize_literal(annotation["quote"]) in normalize_literal(text):
            return True
    return False


def _csv(path: Path, rows: list[dict], columns: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def validated_rankings(manifest_path: Path, results_dir: Path, ks: Iterable[int]):
    """
    Shared controls for evidence evaluation and separately labelled gold proxies.
    """
    manifest_path, results_dir = map(Path, (manifest_path, results_dir))
    manifest, fields = _manifest(manifest_path)
    metadata = _read(results_dir / "metadata.json")
    if metadata.get("version") != 1 or metadata.get("status") != "completed":
        raise ValueError("Scoring requires a completed retrieval replay.")
    if metadata.get("manifest_sha256") != _hash(manifest) or metadata.get("schema_sha256") != manifest["schema_sha256"]:
        raise ValueError("Retrieval results belong to a different evaluation manifest/schema.")
    modes = metadata.get("modes", [])
    if not modes or len(modes) != len(set(modes)) or any(mode not in (*MODES, *VARIANTS) for mode in modes):
        raise ValueError("Retrieval metadata contains invalid modes.")
    variant_labels = [label for label in modes if label in VARIANTS]
    if variant_labels and "hybrid" not in modes:
        raise ValueError("Hybrid variants are missing their matched hybrid baseline.")

    # Older core-only replays have no label_configs; variants must prove controls.
    if "label_configs" in metadata or variant_labels:
        expected_configs = _label_configs(metadata.get("retrieval_config", {}), modes, metadata.get("top_k", 0))
        if metadata.get("label_configs") != expected_configs:
            raise ValueError("Retrieval variant configurations differ from the controlled protocol.")
    if "variants" in metadata and metadata["variants"] != variant_labels:
        raise ValueError("Retrieval variant labels and configurations are inconsistent.")
    if metadata.get("agents") != list(AGENTS):
        raise ValueError("Retrieval comparison requires both frozen agent plans.")
    queries_index, _ = _queries(manifest, fields, Path(metadata["queries_dir"]))
    if _hash(queries_index) != metadata.get("queries_manifest_sha256"):
        raise ValueError("Queries changed after retrieval replay.")
    identities = metadata.get("index_identities", {})
    for doc in manifest["documents"]:
        if _index_identity(_path(doc["paper_dir"], manifest_path), doc["source_sha256"]) != identities.get(doc["document_id"]):
            raise ValueError(f"Index changed since replay: {doc['document_id']}.")
    ks = tuple(sorted(set(ks)))
    if not ks or any(isinstance(k, bool) or not isinstance(k, int) or k < 1 for k in ks):
        raise ValueError("k values must be positive integers.")
    if max(ks) > metadata.get("top_k", 0):
        raise ValueError("Cannot score a k larger than the saved retrieval top_k.")
    expected = {(doc["document_id"], field, agent, mode) for doc in manifest["documents"]
                for field in fields for agent in AGENTS for mode in modes}
    rankings = defaultdict(list)
    with (results_dir / "rankings.jsonl").open(encoding="utf-8") as stream:
        for line, value in enumerate(stream, 1):
            if not value.strip():
                continue
            row = json.loads(value)
            key = (row.get("document_id"), row.get("field_name"), row.get("agent"), row.get("mode"))
            rank = row.get("rank")
            if key not in expected or isinstance(rank, bool) or not isinstance(rank, int) or not 1 <= rank <= metadata["top_k"]:
                raise ValueError(f"Invalid or incompatible ranking record at line {line}.")
            rankings[key].append(row)
    for key, rows in rankings.items():
        rows.sort(key=lambda row: row["rank"])
        if [row["rank"] for row in rows] != list(range(1, len(rows) + 1)):
            raise ValueError(f"Duplicate or noncontiguous ranks for {key}.")
    return manifest, fields, metadata, rankings, ks


def score_retrieval(manifest_path: Path, evidence_path: Path, results_dir: Path, output_dir: Path,
                    *, ks: Iterable[int] = (1, 5, 10)) -> Path:
    """
    Score annotated evidence groups; unannotated fields are not successes.
    """
    manifest, fields, metadata, rankings, ks = validated_rankings(manifest_path, results_dir, ks)
    modes = metadata["modes"]
    variant_labels = [mode for mode in modes if mode in VARIANTS]
    evidence_path, output_dir = Path(evidence_path), Path(output_dir)
    annotations = _annotations(evidence_path, manifest, fields)
    if not annotations:
        raise ValueError("No annotated evidence; fill the evidence CSV before scoring.")
    records = []
    for doc in manifest["documents"]:
        for field in fields:
            groups = annotations.get((doc["document_id"], field))
            if not groups:
                continue
            for agent in AGENTS:
                for mode in modes:
                    key = (doc["document_id"], field, agent, mode)
                    rows = rankings.get(key, [])
                    first = {}
                    for group_id, alternatives in groups.items():
                        hits = [row["rank"] for row in rows if any(_matches(item, row) for item in alternatives)]
                        first[group_id] = min(hits) if hits else None
                    earliest = min((rank for rank in first.values() if rank is not None), default=None)
                    item = {"document_id": key[0], "field_name": field, "agent": agent, "mode": mode,
                            "required_groups": len(groups), "ranking_items": len(rows),
                            "missing_ranking": not rows, "reciprocal_rank": 1 / earliest if earliest and earliest <= max(ks) else 0.0}
                    for k in ks:
                        found = sum(rank is not None and rank <= k for rank in first.values())
                        item.update({f"hit_at_{k}": int(found > 0), f"group_coverage_at_{k}": found / len(groups),
                                     f"complete_coverage_at_{k}": int(found == len(groups))})
                    records.append(item)
    metrics = ["reciprocal_rank"] + [f"{name}_at_{k}" for k in ks for name in ("hit", "group_coverage", "complete_coverage")]
    def aggregate(items: list[dict]) -> dict:
        return {"evaluated_units": len(items), "missing_rankings": sum(row["missing_ranking"] for row in items),
                **{metric: sum(row[metric] for row in items) / len(items) if items else None for metric in metrics}}
    by_mode = {mode: aggregate([row for row in records if row["mode"] == mode]) for mode in modes}
    by_agent_mode = {f"{agent}/{mode}": aggregate([row for row in records if row["agent"] == agent and row["mode"] == mode])
                     for agent in AGENTS for mode in modes}
    per_field = [{"field_name": field, "mode": mode, **aggregate([row for row in records if row["field_name"] == field and row["mode"] == mode])}
                 for field in fields for mode in modes]
    matched = {(row["document_id"], row["field_name"], row["agent"], row["mode"]): row for row in records}
    variant_comparisons = {}
    for variant in variant_labels:
        pairs = [(row, matched[(row["document_id"], row["field_name"], row["agent"], "hybrid")])
                 for row in records if row["mode"] == variant]
        variant_comparisons[variant] = {"baseline": "hybrid", "pairs": len(pairs), "overrides": VARIANTS[variant],
            "difference_from_hybrid": {metric: sum(current[metric] - baseline[metric] for current, baseline in pairs) / len(pairs)
                                       for metric in metrics},
            "interpretation": "Paired descriptive retrieval comparison. Positive differences favour the variant. "
                              "No inference about final extraction correctness; neighbour removal also reduces context volume."}
    summary = {"version": 1, "manifest_sha256": _hash(manifest), "evidence_file_sha256": hashlib.sha256(evidence_path.read_bytes()).hexdigest(),
               "retrieval_metadata_sha256": _hash(metadata), "ks": list(ks), "modes": list(modes),
               "total_document_fields": len(manifest["documents"]) * len(fields),
               "annotated_document_fields": len(annotations),
               "unannotated_document_fields": len(manifest["documents"]) * len(fields) - len(annotations),
               "annotation_coverage": len(annotations) / (len(manifest["documents"]) * len(fields)),
               "by_mode": by_mode, "by_agent_mode": by_agent_mode,
               "label_configs": metadata.get("label_configs"), "variant_comparisons": variant_comparisons,
               "metric_note": "Normalized literal evidence hits with optional page/source constraints; not semantic recall/precision. "
                              "Each ranked seed includes individually located neighbours. Macro means over annotated document-field-agent units; "
                              f"reciprocal rank is truncated at {max(ks)}. Unannotated fields are excluded; missing rankings score zero."}
    _new_output(output_dir)
    _write(output_dir / "summary.json", summary)
    _csv(output_dir / "records.csv", records, list(records[0]))
    _csv(output_dir / "per_field.csv", per_field, ["field_name", "mode", "evaluated_units", "missing_rankings", *metrics])
    lines = ["# Retrieval evaluation", "", summary["metric_note"], "",
             f"Annotated document-fields: {len(annotations)}/{summary['total_document_fields']}. "
             f"Unannotated: {summary['unannotated_document_fields']}.", "",
             "| Mode | Units | Missing rankings | " + " | ".join(metrics) + " |",
             "|---|---:|---:|" + "---:|" * len(metrics)]
    for mode, values in by_mode.items():
        lines.append(f"| {mode} | {values['evaluated_units']} | {values['missing_rankings']} | "
                     + " | ".join(f"{values[metric]:.4f}" for metric in metrics) + " |")
    if variant_comparisons:
        lines.extend(["", "## Hybrid design ablations", "",
                      "All labels use the same frozen plans, index generations and ranked-seed budget. "
                      "Neighbour removal reduces the available context. These comparisons measure retrieval evidence coverage, "
                      "not end-to-end extraction correctness.", "",
                      "Positive paired differences favour the variant; zero is a measured tie.", "",
                      "| Variant | Paired units | " + " | ".join("Δ " + metric for metric in metrics) + " |",
                      "|---|---:|" + "---:|" * len(metrics)])
        for variant, values in variant_comparisons.items():
            lines.append(f"| {variant} | {values['pairs']} | "
                         + " | ".join(f"{values['difference_from_hybrid'][metric]:.4f}" for metric in metrics) + " |")
    (output_dir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return output_dir
