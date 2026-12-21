"""
Run controlled extraction and overall recovery comparisons.

This module uses the existing pipeline.
It never changes extraction logic or considers a failed scientific quality check to be a failed execution.
"""
from __future__ import annotations

import fcntl
import hashlib
import importlib.metadata
import json
import os
import shlex
import subprocess
import sys
import time
import urllib.request
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


CONFIGURATIONS = ("single_a", "dual", "dual_no_recovery")
RECOVERY_FLAGS = ("EXTRACTION_ENABLE_FALLBACK", "EXTRACTION_ENABLE_DEEP_SCAN", "EXTRACTION_ENABLE_VLM")
CONTROLLED_ENVIRONMENT = {
    "EXTRACTION_RETRIEVAL_MODE": "hybrid",
    "EXTRACTION_INCLUDE_HEADER": "1",
    "EXTRACTION_ENABLE_ADAPTIVE_RETRIEVAL": "1",
    "EXTRACTION_ENABLE_FALLBACK": "1",
    "EXTRACTION_ENABLE_DEEP_SCAN": "1",
    "EXTRACTION_ENABLE_VLM": "1",
    # The pipeline itself only calls an adjudicator in dual mode.
    "EXTRACTION_ENABLE_LLM_ADJUDICATOR": "1",
    "OLLAMA_TEMPERATURE": "0.0",
}
_ENVIRONMENT_PREFIXES = (
    "EXTRACTION_", "FINAL_", "ADJUDICATOR_", "VLM_", "OLLAMA_",
    "EMBEDDING_", "RAG_", "INGESTION_", "NEMOTRON_",
)


def _canonical_hash(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                    allow_nan=False, separators=(",", ":")).encode("utf-8")).hexdigest()


def _file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, value: Any) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                         encoding="utf-8")
    temporary.replace(path)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _safe_id(value: Any) -> str:
    if not isinstance(value, str) or not value or value in {".", ".."} or Path(value).name != value:
        raise ValueError(f"Invalid document_id: {value!r}")
    return value


def _code_identity() -> dict[str, str]:
    root = Path(__file__).resolve().parents[1]
    paths = [path for folder in ("agents", "ingestion_pipeline", "rag_pipeline", "llms")
             for path in (root / folder).rglob("*") if path.suffix in {".py", ".yaml"}]
    paths += [path for path in (root / "requirements.txt", Path(__file__)) if path.is_file()]
    return {str(path.relative_to(root)): _file_hash(path) for path in sorted(paths)}


def _package_identity() -> dict[str, str | None]:
    versions = {}
    for package in ("crewai", "pydantic", "chromadb", "transformers", "torch", "sentence-transformers"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    return versions


def _model_identities(base_url: str, names: list[str]) -> dict[str, str | None]:
    """
    Resolve mutable Ollama tags without loading a model or generating text.
    """
    try:
        with urllib.request.urlopen(base_url.rstrip("/") + "/api/tags", timeout=5) as response:
            installed = json.loads(response.read().decode("utf-8")).get("models", [])
    except (OSError, ValueError):
        installed = []
    identities = {}
    for name in names:
        name = name.removeprefix("ollama/")
        aliases = {name, name + ":latest"} if ":" not in name else {name}
        identities[name] = next((entry.get("digest") for entry in installed
                                 if entry.get("name") in aliases or entry.get("model") in aliases), None)
    return identities


def _indexed_identity(paper_dir: Path, source_sha256: str) -> dict[str, Any]:
    manifest_path = paper_dir / "manifest.json"
    if not manifest_path.is_file():
        raise ValueError(f"Missing ingestion/index artefacts: {paper_dir}. Prepare them before this comparison.")
    manifest = _read_json(manifest_path)
    if manifest.get("document", {}).get("source_sha256") != source_sha256:
        raise ValueError(f"The ingestion artefacts belong to a different PDF: {paper_dir}")
    if manifest.get("status", {}).get("text") != "success" or manifest.get("rag_pipeline", {}).get("status") != "indexed":
        raise ValueError(f"Document is not successfully ingested and indexed: {paper_dir}")
    # This contract excludes timing files and retrieval caches, which can change
    # between experiments without changing the indexed evidence.
    if not _verified_inventory(paper_dir, manifest):
        raise ValueError(f"Ingestion artefacts changed or have no verified inventory: {paper_dir}")
    return {"pipeline": manifest.get("pipeline"), "rag_pipeline": manifest.get("rag_pipeline")}


def _verified_inventory(paper_dir: Path, manifest: dict[str, Any]) -> bool:
    # Importing ingestion_pipeline.contracts also imports the package's heavy initialiser.
    # Reproduce its dependency-free inventory check here instead.
    expected = manifest.get("pipeline", {}).get("artifact_inventory")
    if not isinstance(expected, dict) or not expected:
        return False
    root = paper_dir.resolve()
    paths = [root / name for name in ("metadata.json", "sections.json", "text.txt")]
    for folder in ("tables", "figures"):
        paths.extend((root / folder).rglob("*"))
    try:
        actual = {}
        for path in paths:
            if path.is_file():
                if not path.resolve().is_relative_to(root):
                    return False
                actual[str(path.relative_to(root))] = _file_hash(path)
        return actual == expected
    except OSError:
        return False


def _completion(path: Path, field_names: list[str]) -> tuple[bool, str, str | None]:
    if not path.is_file():
        return False, "final_response.json was not produced", None
    try:
        payload = _read_json(path)
        # This existing contract has no external dependencies and explicitly distinguishes execution completeness from scientific quality.
        from backend.app.runtime_contract import extraction_completion
        complete, error = extraction_completion(payload, field_names)
        quality = payload.get("quality_status") if isinstance(payload, dict) else None
        return complete, error, quality
    except (OSError, ValueError, TypeError, AttributeError) as exc:
        return False, f"Invalid final_response.json: {exc}", None


def _stream_command(command: list[str], log_path: Path, environment: dict[str, str]) -> int:
    with log_path.open("a", encoding="utf-8") as log:
        log.write(f"\n[{_now()}] {shlex.join(command)}\n")
        log.flush()
        with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              text=True, encoding="utf-8", errors="replace", env=environment) as process:
            assert process.stdout is not None
            for line in process.stdout:
                log.write(line)
                log.flush()
            return process.wait()


@contextmanager
def _run_lock(output_dir: Path):
    with (output_dir / ".evaluation.lock").open("a+") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError(f"Another process is using {output_dir}") from exc
        try:
            yield
        finally:
            fcntl.flock(stream, fcntl.LOCK_UN)


def run_experiment(manifest_path: Path, queries_dir: Path, output_dir: Path, *,
                   configuration: str = "single_a", base_url: str = "http://ollama:11434",
                   resume: bool = False, model: str | None = None,
                   preprocess: bool = False, dry_run: bool = False) -> list[dict[str, Any]]:
    """
    Run all manifest documents with frozen queries and recorded controls.

    dual_no_recovery retains both extractors, adjudication, header evidence and adaptive retrieval, disabling only fallback, deep scan and visual recovery.
    Its comparison with dual measures recovery as a whole.

    resume only reuses an output directory whose inputs, code, package versions, environment and model digests are unchanged.
    A scientific quality failure is recorded but does not make a technically complete run fail.
    dry_run validates local inputs and prints commands without writing files, contacting Ollama, or calling any pipeline.
    """
    if configuration not in CONFIGURATIONS:
        raise ValueError(f"configuration must be one of {CONFIGURATIONS}")
    manifest_path, queries_dir, output_dir = Path(manifest_path), Path(queries_dir), Path(output_dir)
    manifest = _read_json(manifest_path)
    if manifest.get("version") != 1 or not isinstance(manifest.get("schema"), dict):
        raise ValueError("Unsupported evaluation manifest; expected version 1 and a schema snapshot")
    schema = manifest["schema"]
    schema_hash = _canonical_hash(schema)
    if manifest.get("schema_sha256") != schema_hash:
        raise ValueError("The schema snapshot no longer matches schema_sha256")
    fields = schema.get("fields", [])
    field_names = [field.get("field_name") for field in fields if isinstance(field, dict)]
    if not fields or len(field_names) != len(fields) or any(not isinstance(name, str) or not name for name in field_names) or len(set(field_names)) != len(field_names):
        raise ValueError("The schema requires distinct, nonempty field names")
    effective_model = (model or schema.get("model") or schema.get("model_name") or os.environ.get("OLLAMA_MODEL") or "").strip()
    if not effective_model:
        raise ValueError("Declare a model in the schema or pass model explicitly")
    queries_manifest = _read_json(queries_dir / "queries_manifest.json")
    if queries_manifest.get("manifest_sha256") != _canonical_hash(manifest) or queries_manifest.get("schema_sha256") != schema_hash:
        raise ValueError("Frozen queries belong to a different evaluation manifest or schema")
    entries = queries_manifest.get("documents", [])
    by_id = {_safe_id(entry["document_id"]): entry for entry in entries}
    documents = manifest.get("documents", [])
    if not documents or len(by_id) != len(entries):
        raise ValueError("An evaluation requires documents and distinct frozen-query document IDs")
    document_ids = [_safe_id(document["document_id"]) for document in documents]
    if len(set(document_ids)) != len(document_ids) or set(by_id) != set(document_ids):
        raise ValueError("Manifest and frozen-query documents must match exactly")
    if len({document.get("source_sha256") for document in documents}) != len(documents):
        raise ValueError("Evaluation documents must have distinct PDF content identities")

    environment = dict(os.environ)
    environment.update(CONTROLLED_ENVIRONMENT)
    extractor_mode = "dual" if configuration == "dual_no_recovery" else configuration
    if configuration == "dual_no_recovery":
        environment.update({name: "0" for name in RECOVERY_FLAGS})
    environment.update({"EXTRACTION_EXTRACTOR_MODE": extractor_mode,
                        "OLLAMA_MODEL": effective_model, "OLLAMA_BASE_URL": base_url.rstrip("/")})
    environment.setdefault("OLLAMA_NUM_CTX", "16384")

    # An inherited path must never replace this experiment's document plans.
    environment.pop("EXTRACTION_QUERY_PLANS", None)
    recorded_env = {key: value for key, value in sorted(environment.items())
                    if key.startswith(_ENVIRONMENT_PREFIXES) or key == "SKIP_CONTEXT_SELFTEST"}
    identities = []
    query_paths = {}
    for document in documents:
        document_id = document["document_id"]
        pdf = Path(document["pdf"])
        if not pdf.is_file() or _file_hash(pdf) != document.get("source_sha256"):
            raise ValueError(f"PDF missing or changed since preparation: {pdf}")
        entry = by_id[document_id]
        query_path = (queries_dir / entry["query_plans"]).resolve()
        if not query_path.is_relative_to(queries_dir.resolve()) or not query_path.is_file():
            raise ValueError(f"Invalid frozen-query path for {document_id}")
        plans = _read_json(query_path)
        if entry.get("source_sha256") != document["source_sha256"] or entry.get("query_sha256") != _canonical_hash(plans):
            raise ValueError(f"Frozen queries changed or belong to another PDF: {document_id}")
        if not isinstance(plans, dict) or set(plans) != set(field_names) or any(
                not isinstance(plans[name], dict) or not isinstance(plans[name].get("plans"), dict)
                or not all(isinstance(plans[name]["plans"].get(label), dict) for label in ("A", "B"))
                for name in field_names):
            raise ValueError(f"Frozen queries must cover both planners for every schema field: {document_id}")
        paper_dir = Path(document["paper_dir"])
        indexed = None if preprocess else _indexed_identity(paper_dir, document["source_sha256"])
        if preprocess and paper_dir.name != pdf.stem:
            raise ValueError("Preprocessing requires paper_dir to have the PDF stem; use the standard ingestion layout")
        query_paths[document_id] = query_path
        identities.append({"document_id": document_id, "pdf": str(pdf), "paper_dir": str(paper_dir),
                           "source_sha256": document["source_sha256"], "query_sha256": entry["query_sha256"],
                           "indexed_evidence": indexed})

    commands = {}
    for document in documents:
        document_id = document["document_id"]
        command = [sys.executable, "-m", "agents.crew_pipeline", "--paper-dir", str(document["paper_dir"]),
                   "--schema", str(output_dir / "schema_used.json"), "--output-dir", str(output_dir / document_id),
                   "--query-plans", str(query_paths[document_id]), "--retrieval-mode", "hybrid",
                   "--extractor-mode", extractor_mode, "--base-url", base_url.rstrip("/"), "--model", effective_model]
        commands[document_id] = command
    if dry_run:
        print("Recovery controls: " + " ".join(f"{name}={environment[name]}" for name in RECOVERY_FLAGS))
        for document in documents:
            if preprocess:
                print(shlex.join(_ingestion_command(document)))
                print(shlex.join(_index_command(document)))
            print(shlex.join(commands[document["document_id"]]))
        return [{"document_id": document["document_id"], "status": "dry_run", "configuration": configuration,
                 "recovery_controls": {name: environment[name] for name in RECOVERY_FLAGS},
                 "command": commands[document["document_id"]]}
                for document in documents]

    model_names = [effective_model, environment.get("OLLAMA_VLM_MODEL", "qwen3-vl:30b")]
    models = _model_identities(base_url, model_names)
    identity = {"version": 1, "manifest_sha256": _canonical_hash(manifest), "schema_sha256": schema_hash,
                "configuration": configuration, "model": effective_model, "base_url": base_url.rstrip("/"),
                "environment": recorded_env, "code": _code_identity(), "packages": _package_identity(),
                "models": models, "documents": identities, "preprocess": preprocess}
    fingerprint = _canonical_hash(identity)
    if output_dir.exists() and not resume:
        raise ValueError(f"Output directory already exists; choose another directory or explicitly resume: {output_dir}")
    if resume and not output_dir.is_dir():
        raise ValueError("resume requires an existing experiment output directory")
    output_dir.mkdir(parents=True, exist_ok=resume)
    with _run_lock(output_dir):
        config_path = output_dir / "run_config.json"
        if resume:
            if not all(models.values()):
                raise ValueError("Cannot certify resume: one or more Ollama model digests could not be verified")
            if not config_path.is_file() or _read_json(config_path).get("fingerprint") != fingerprint:
                raise ValueError("Cannot resume with changed inputs, model, code, packages or configuration; choose a new output directory")
            if not (output_dir / "schema_used.json").is_file() or _canonical_hash(_read_json(output_dir / "schema_used.json")) != schema_hash:
                raise ValueError("The saved schema snapshot changed; choose a new output directory")
        else:
            _write_json(config_path, {**identity, "fingerprint": fingerprint, "started_at": _now(),
                                      "temperature": 0.0, "models_verified": all(models.values())})
            _write_json(output_dir / "schema_used.json", schema)

        results = []
        for document in documents:
            document_id = document["document_id"]
            document_dir = output_dir / document_id
            record_path = document_dir / "source_document.json"
            if resume and record_path.is_file():
                previous = _read_json(record_path)
                complete, _, quality = _completion(document_dir / "final_response.json", field_names)
                if previous.get("execution_status") == "completed" and complete:
                    if previous.get("source_sha256") != document["source_sha256"] or previous.get("final_response_sha256") != _file_hash(document_dir / "final_response.json"):
                        raise ValueError(f"Saved outputs changed after the experiment: {document_id}; choose a new output directory")
                    print(f"{document_id}: reused complete execution (quality={quality})", flush=True)
                    results.append({"document_id": document_id, "status": "completed", "quality_status": quality,
                                    "output_dir": str(document_dir), "reused": True})
                    continue
            document_dir.mkdir(exist_ok=resume)
            source = {"paper_id": document_id, "document_id": document_id, "source_path": str(Path(document["pdf"]).resolve()),
                      "source_sha256": document["source_sha256"], "execution_status": "processing", "started_at": _now()}
            _write_json(record_path, source)
            print(f"{document_id}: {configuration} extraction started", flush=True)
            timer = time.perf_counter()
            status, error, quality = "completed", "", None
            try:
                if preprocess:
                    if _stream_command(_ingestion_command(document), document_dir / "ingestion.log", environment):
                        status, error = "ingestion_failed", "Ingestion subprocess failed"
                    elif _stream_command(_index_command(document), document_dir / "rag.log", environment):
                        status, error = "rag_failed", "Indexing subprocess failed"
                    else:
                        _indexed_identity(Path(document["paper_dir"]), document["source_sha256"])
                if status == "completed":
                    if _stream_command(commands[document_id], document_dir / "extraction.log", environment):
                        status, error = "extraction_failed", "Extraction subprocess failed"
                    else:
                        complete, error, quality = _completion(document_dir / "final_response.json", field_names)
                        if not complete:
                            status = "field_failures"
            except (OSError, ValueError) as exc:
                status, error = "execution_failed", str(exc)
            result = {"document_id": document_id, "status": status, "quality_status": quality,
                      "output_dir": str(document_dir), "error": error, "reused": False,
                      "elapsed_seconds": round(time.perf_counter() - timer, 3), "finished_at": _now()}
            _write_json(record_path, {**source, "execution_status": status, "quality_status": quality,
                                      "error": error, "finished_at": result["finished_at"],
                                      "final_response_sha256": _file_hash(document_dir / "final_response.json")
                                      if (document_dir / "final_response.json").is_file() else None})
            with (output_dir / "summary.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(result, ensure_ascii=False) + "\n")
            results.append(result)
            _write_json(output_dir / "execution_summary.json", {"configuration": configuration, "documents": results,
                         "failed_documents": sum(item["status"] != "completed" for item in results)})
            print(f"{document_id}: {status} (quality={quality})", flush=True)
        # Also publish a complete summary when every document was reused.
        _write_json(output_dir / "execution_summary.json", {"configuration": configuration, "documents": results,
                     "failed_documents": sum(item["status"] != "completed" for item in results)})
        return results


def _ingestion_command(document: dict[str, Any]) -> list[str]:
    return [sys.executable, "-m", "ingestion_pipeline.run_ingestion_pipeline", str(document["pdf"]),
            "--output", str(Path(document["paper_dir"]).parent)]


def _index_command(document: dict[str, Any]) -> list[str]:
    return [sys.executable, "-m", "rag_pipeline.run_rag_pipeline", "--paper-dir", str(document["paper_dir"])]
