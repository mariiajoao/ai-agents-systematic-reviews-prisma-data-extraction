"""
Small component checks, with one PDF per invocation and explicit limits.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from backend.app.runtime_contract import extraction_completion

from .common import digest, discover_documents, file_digest, read_csv, read_json, write_csv, write_json
from .proxies import LIMITATION, _new, literal_present, read_artifact, reference_rows, reference_strings, single_manifest
from .retrieval import _index_identity, _queries, normalize_literal
from .scoring import _schema_value_check, normalise


def query_checks(manifest_path: Path, gold_path: Path, queries_dir: Path, output_dir: Path) -> Path:
    manifest, document = single_manifest(manifest_path)
    fields = manifest["schema"]["fields"]
    index, plans = _queries(manifest, [field["field_name"] for field in fields], Path(queries_dir))
    gold = reference_rows(manifest, gold_path)
    rows, cases = [], []
    for field in fields:
        name = field["field_name"]
        for agent, plan in plans[document["document_id"]][name]["plans"].items():
            case = {"document_id": document["document_id"], "field_name": name, "agent": agent,
                    "schema_field": field, "plan": plan,
                    "gold": gold.get((document["document_id"], name), {}), "source_sha256": document["source_sha256"]}
            cases.append(case)
            rows.append({"document_id": document["document_id"], "field_name": name, "agent": agent,
                         "case_sha256": digest(case), "description": field.get("description", ""),
                         "gold_value": case["gold"].get("gold_value", ""), "queries": json.dumps(plan["queries"], ensure_ascii=False),
                         "search_dimensions": json.dumps(plan.get("search_dimensions", []), ensure_ascii=False),
                         "query_count": len(plan["queries"]),
                         "distinct_queries": len({normalize_literal(query) for query in plan["queries"]}),
                         "adequacy": "", "component_coverage": "", "notes": ""})
    _new(Path(output_dir))
    write_json(Path(output_dir) / "cases.json", cases)
    write_json(Path(output_dir) / "metadata.json", {"version": 1, "cases_sha256": digest(cases),
        "queries_manifest_sha256": digest(index), "gold_file_sha256": file_digest(Path(gold_path)),
        "reference_scope": "schema_and_published_gold",
        "rubric": {"adequacy": "0 unrelated; .5 partly appropriate; 1 appropriate to the schema field",
                   "component_coverage": "0 misses reference components; .5 partial; 1 covers the reference components"},
        "limitation": "One evaluator judges query instructions against the schema and published gold only. "
                      "This does not establish coverage of the primary article or absence of unsupported assumptions."})
    write_csv(Path(output_dir) / "ratings.csv", list(rows[0]), rows)
    return Path(output_dir)


def score_query_checks(checks_dir: Path, ratings_path: Path, output_dir: Path) -> Path:
    metadata, cases = read_json(Path(checks_dir) / "metadata.json"), read_json(Path(checks_dir) / "cases.json")
    if metadata.get("cases_sha256") != digest(cases):
        raise ValueError("Query cases changed after export")
    expected = {(case["document_id"], case["field_name"], case["agent"]): digest(case) for case in cases}
    case_by_key = {(case["document_id"], case["field_name"], case["agent"]): case for case in cases}
    rows, seen = [], set()
    for row in read_csv(Path(ratings_path)):
        key = row["document_id"], row["field_name"], row["agent"]
        if key in seen or expected.get(key) != row.get("case_sha256"):
            raise ValueError("Unknown, duplicate or changed query case")
        case = case_by_key[key]
        if (json.loads(row.get("queries", "null")) != case["plan"]["queries"]
                or json.loads(row.get("search_dimensions", "null")) != case["plan"].get("search_dimensions", [])
                or row.get("description", "") != case["schema_field"].get("description", "")
                or row.get("gold_value", "") != case["gold"].get("gold_value", "")):
            raise ValueError("Readonly query/reference content changed in the ratings CSV")
        seen.add(key)
        scores = {name: None if not row.get(name, "").strip() else float(row[name])
                  for name in ("adequacy", "component_coverage")}
        if any(value is not None and value not in (0, .5, 1) for value in scores.values()):
            raise ValueError("Query ratings must be blank, 0, .5 or 1")
        rows.append({**row, **scores})
    if seen != set(expected):
        raise ValueError("Preserve every query rating row; leave unjudged scores blank")
    groups = {}
    for agent in sorted({case["agent"] for case in cases}):
        groups[agent] = {}
        for name in ("adequacy", "component_coverage"):
            judged = [row[name] for row in rows if row["agent"] == agent and row[name] is not None]
            groups[agent][name] = {"assessed": len(judged), "mean": sum(judged) / len(judged) if judged else None}
    _new(Path(output_dir))
    write_json(Path(output_dir) / "summary.json", {"version": 1, "by_agent": groups,
        "ratings_sha256": file_digest(Path(ratings_path)), "limitation": metadata["limitation"]})
    return Path(output_dir)


def _pages(text: str) -> dict[int, str]:
    parts = re.split(r"===\s*Page\s+(\d+)\s*===", text)
    return {int(parts[i]): parts[i + 1] for i in range(1, len(parts) - 1, 2)}


def _indexed_chunks(paper: Path, published: dict) -> list[dict]:
    import chromadb
    from rag_pipeline.config import CHROMA_CONFIG
    collection = chromadb.PersistentClient(path=str(paper / CHROMA_CONFIG["persist_dir"])).get_collection(
        published["rag_pipeline"]["collection"])
    if collection.count() != published["rag_pipeline"]["chunks_total"]:
        raise ValueError("Published chunk count differs from the collection")
    result = []
    for offset in range(0, collection.count(), 1000):
        batch = collection.get(offset=offset, limit=1000, include=["documents", "metadatas"])
        result.extend({"id": key, "text": text, "metadata": metadata or {}}
                      for key, text, metadata in zip(batch["ids"], batch["documents"], batch["metadatas"]))
    return result


def representation_checks(manifest_path: Path, gold_path: Path, output_dir: Path, *, chunk_loader=None) -> Path:
    manifest, document = single_manifest(manifest_path)
    paper = Path(document["paper_dir"]).resolve()
    identity = _index_identity(paper, document["source_sha256"])
    published = read_json(paper / "manifest.json")
    inventory = published["pipeline"].get("artifact_inventory", {})
    texts = {}
    for filename, expected_hash in inventory.items():
        path = (paper / filename).resolve()
        if not path.is_relative_to(paper) or file_digest(path) != expected_hash:
            raise ValueError("Published ingestion artefact is missing, changed or outside the document directory")
        if path.suffix.lower() in {".txt", ".json"}:
            texts[filename] = read_artifact(path)
    chunks = (chunk_loader or _indexed_chunks)(paper, published)
    if len(chunks) != published["rag_pipeline"].get("chunks_total") or len({chunk["id"] for chunk in chunks}) != len(chunks):
        raise ValueError("Chunk count/identity differs from the published index")
    if _index_identity(paper, document["source_sha256"]) != identity:
        raise ValueError("Index changed during representation inspection")
    rows = []
    for chunk in chunks:
        location = chunk.get("metadata") or {}
        source, page = location.get("source_file"), location.get("page")
        source_known = source in texts
        narrative = location.get("content_type") == "narrative"
        source_text = _pages(texts[source]).get(page, "") if source_known and narrative else texts.get(source, "")
        rows.append({"document_id": document["document_id"], "chunk_id": chunk["id"], "source_file": source,
            "page": page, "content_type": location.get("content_type"), "source_in_inventory": source_known,
            "page_in_range": isinstance(page, int) and not isinstance(page, bool) and page >= 1
                and (document.get("pages") is None or page <= document["pages"]),
            "nonempty_text": bool(str(chunk.get("text", "")).strip()),
            "narrative_literal_at_declared_page": literal_present(chunk["text"], source_text) if narrative and source_known else None})
    gold = reference_rows(manifest, gold_path)
    probes = []
    for field in manifest["schema"]["fields"]:
        name = field["field_name"]
        reference = gold.get((document["document_id"], name), {})
        needles = reference_strings(reference)
        artifacts = [filename for filename, text in texts.items() if any(literal_present(needle, text) for needle in needles)]
        hits = [chunk["id"] for chunk in chunks if any(literal_present(needle, chunk["text"]) for needle in needles)]
        probes.append({"document_id": document["document_id"], "field_name": name, "gold_value": reference.get("gold_value", ""),
            "eligible": bool(needles), "artifact_matches": json.dumps(artifacts), "chunk_matches": json.dumps(hits),
            "literal_in_artifact": bool(artifacts) if needles else None,
            "literal_in_chunk": bool(hits) if needles else None,
            "possible_chunking_loss": bool(artifacts) and not hits if needles else None})
    _new(Path(output_dir))
    write_json(Path(output_dir) / "chunks.json", chunks)
    write_csv(Path(output_dir) / "chunk_checks.csv", list(rows[0]) if rows else ["chunk_id"], rows)
    write_csv(Path(output_dir) / "gold_probes.csv", list(probes[0]), probes)
    write_json(Path(output_dir) / "summary.json", {"version": 1, "index_identity": identity,
        "chunks_sha256": digest(chunks), "gold_file_sha256": file_digest(Path(gold_path)), "chunks": len(rows),
        "missing_sources": sum(not row["source_in_inventory"] for row in rows),
        "invalid_pages": sum(not row["page_in_range"] for row in rows),
        "narrative_literal_mismatches": sum(row["narrative_literal_at_declared_page"] is False for row in rows),
        "possible_gold_string_losses": sum(row["possible_chunking_loss"] is True for row in probes),
        "limitation": LIMITATION + " Structural checks do not judge table cells, visual crops or scientific field fit. "
            "Possible losses include text split across chunks and matches in artefacts not intended for indexing."})
    return Path(output_dir)


def audit_cases(manifest_path: Path, run_dir: Path, output_dir: Path) -> Path:
    manifest, document = single_manifest(manifest_path)
    folder = discover_documents(manifest, Path(run_dir)).get(document["document_id"])
    if folder is None:
        raise ValueError("No output corresponds to this PDF")
    fields = {field["field_name"]: field for field in manifest["schema"]["fields"]}
    directories, invalid_json, inventory = {}, [], {}
    for directory in sorted((folder / "fields").glob("*")):
        if not directory.is_dir() or directory.name.startswith("."):
            continue
        names, payloads = set(), {}
        for filename in ("query_plans.json", "task_2a_extractor_a.json", "task_2b_extractor_b.json", "field_final.json",
                         "task_2a_evidence_packet.json", "task_2b_evidence_packet.json", "task_3_adjudication.json",
                         "fallback_decision_a.json", "fallback_decision_b.json", "task_4_quality.json"):
            path = directory / filename
            if not path.exists():
                continue
            inventory[str(path.relative_to(folder))] = file_digest(path)
            try:
                payload = read_json(path)
                payloads[filename] = payload
                if isinstance(payload, dict):
                    names.update(set(payload) & set(fields) if filename == "query_plans.json" else [])
                    names.update([payload["field_name"]] if payload.get("field_name") in fields else [])
                    names.update(item["field_name"] for item in payload.get("fields", [])
                                 if isinstance(item, dict) and item.get("field_name") in fields)
            except (ValueError, TypeError) as exc:
                invalid_json.append({"path": str(path.relative_to(folder)), "error": str(exc)})
        if len(names) > 1 or any(name in directories for name in names):
            raise ValueError("Inconsistent or duplicate field directories")
        for name in names:
            directories[name] = (directory, payloads)
    rows = []
    for name, field in fields.items():
        directory, payloads = directories.get(name, (None, {}))
        raw_final = payloads.get("field_final.json")
        final = raw_final if isinstance(raw_final, dict) else None
        candidate_values = []
        for filename in ("task_2a_extractor_a.json", "task_2b_extractor_b.json"):
            payload = payloads.get(filename)
            candidates = payload.get("fields", []) if isinstance(payload, dict) else []
            candidates = candidates if isinstance(candidates, list) else []
            candidate_values.append(candidates[0].get("final_value", candidates[0].get("value"))
                                    if candidates and isinstance(candidates[0], dict) else None)
        disagreement = all(value is not None for value in candidate_values) and normalise(candidate_values[0]) != normalise(candidate_values[1])
        completed, reason = extraction_completion({"final_fields": [final]}, [name]) if isinstance(final, dict) else (False, "Missing or unreadable final field")
        # A correctly represented failure is coherent, although execution is incomplete.
        coherent = completed or (isinstance(final, dict) and final.get("field_name") == name
                                  and final.get("status") == "failed" and reason.startswith("Incomplete extraction:"))
        valid, errors = _schema_value_check(final.get("final_value"), final.get("status", ""), True,
            field.get("validation_constraints")) if isinstance(final, dict) else (None, [])
        location = (final or {}).get("location") or {}
        location = location if isinstance(location, dict) else {}
        source = location.get("source_file")
        paper = Path(document["paper_dir"]).resolve()
        path = (paper / source).resolve() if isinstance(source, str) else None
        known_source = bool(path and path.is_relative_to(paper) and path.is_file())
        excerpt = (final or {}).get("evidence_excerpt") or ""
        source_text = read_artifact(path) if known_source and path.suffix in {".json", ".txt"} else ""
        if location.get("content_type") == "narrative":
            source_text = _pages(source_text).get(location.get("page"), "")
        excerpt_literal = literal_present(excerpt, source_text) if excerpt and source_text else None
        scenarios = [label for label, condition in (
            ("disagreement", disagreement), ("missing_primary_value", any(v is None for v in candidate_values)),
            ("unresolved_final", (final or {}).get("status") in {"not_found", "ambiguous", "low_relevance", "failed"}),
            ("declared_not_reported", (final or {}).get("status") == "not_reported"),
            ("table_or_figure", location.get("content_type") in {"table", "figure"}),
            ("multiple_support_items", len((final or {}).get("supporting_evidence") or []) > 1),
            ("invalid_output", not coherent or valid is False),
            ("review_flag", (final or {}).get("needs_human_review") is True)) if condition]
        rows.append({"document_id": document["document_id"], "field_name": name, "scenarios": json.dumps(scenarios),
            "final_present": isinstance(final, dict), "execution_state_coherent": coherent,
            "field_execution_completed": completed, "execution_issue": reason,
            "schema_value_valid": valid, "schema_errors": json.dumps(errors),
            "query_plan_present": "query_plans.json" in payloads,
            "evidence_packets": sum(key in payloads for key in ("task_2a_evidence_packet.json", "task_2b_evidence_packet.json")),
            "extractor_outputs": sum(key in payloads for key in ("task_2a_extractor_a.json", "task_2b_extractor_b.json")),
            "adjudication_trace_present": "task_3_adjudication.json" in payloads,
            "quality_trace_present": "task_4_quality.json" in payloads, "source_file_exists": known_source,
            "source_file": source, "page": location.get("page"),
            "excerpt_literal_at_declared_source": excerpt_literal,
            "needs_human_review": (final or {}).get("needs_human_review"), "status": (final or {}).get("status"),
            "final_artifact": str(directory / "field_final.json") if directory else ""})
    _new(Path(output_dir))
    write_csv(Path(output_dir) / "cases.csv", list(rows[0]), rows)
    aggregate_path = folder / "final_response.json"
    aggregate_coherent, aggregate_issue = None, "Final aggregate unavailable; inspect field-level coverage"
    if aggregate_path.is_file():
        inventory["final_response.json"] = file_digest(aggregate_path)
        try:
            aggregate_coherent, aggregate_issue = extraction_completion(read_json(aggregate_path), list(fields))
        except ValueError as exc:
            aggregate_coherent, aggregate_issue = False, str(exc)
            invalid_json.append({"path": "final_response.json", "error": str(exc)})
    write_json(Path(output_dir) / "summary.json", {"version": 1, "source_sha256": document["source_sha256"],
        "aggregate_execution_coherent": aggregate_coherent, "aggregate_execution_issue": aggregate_issue,
        "artefact_hashes": inventory, "invalid_json": invalid_json, "expected_fields": len(fields),
        "fields_with_final": sum(row["final_present"] for row in rows),
        "invalid_execution_states": sum(not row["execution_state_coherent"] for row in rows),
        "scenario_counts": {label: sum(label in json.loads(row["scenarios"]) for row in rows)
                            for label in sorted({label for row in rows for label in json.loads(row["scenarios"])})},
        "rq3_fully_answered": False,
        "limitation": "Structural, literal and declared-state inspection of observed cases; not a controlled fault-injection experiment. "
            "A missing stage can be intentional in single/fast paths. Literal source matching does not establish semantic support, "
            "true absence, evidence completeness, or benefit to a human reviewer."})
    return Path(output_dir)
