"""
Stable contracts for checkpoints and human corrections.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
import urllib.request
import importlib.metadata
from pathlib import Path
from typing import Any

from .models import ExtractionField


def canonical_hash(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                    allow_nan=False, separators=(",", ":")).encode()).hexdigest()


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def human_context_fingerprint(field_definition: dict, pdf_path: Path, *, schema_context: dict | None = None) -> str:
    """
    A review remains valid only for the same source and extraction purpose.
    """
    definition = ExtractionField.model_validate(field_definition).model_dump(mode="json", exclude_none=True)
    return canonical_hash({"version": 1, "field": definition, "source_sha256": file_hash(pdf_path),
                           "schema_context": schema_context or {}})


def human_contract_from_ingestion(field_definition: dict, paper_dir: Path, *, schema_context: dict) -> str:
    manifest = json.loads((paper_dir / "manifest.json").read_text(encoding="utf-8"))
    source_digest = (manifest.get("document") or {}).get("source_sha256")
    if not source_digest:
        raise ValueError("Source identity is required to reuse a human correction")
    definition = ExtractionField.model_validate(field_definition).model_dump(mode="json", exclude_none=True)
    return canonical_hash({"version": 1, "field": definition, "source_sha256": source_digest,
                           "schema_context": schema_context})


def execution_environment() -> dict:
    """
    Include inference options, including seed/context and visual model identity.
    """
    prefixes = ("EXTRACTION_", "FINAL_", "ADJUDICATOR_", "VLM_", "OLLAMA_", "EMBEDDING_", "RAG_")
    return {key: value for key, value in sorted(os.environ.items()) if key.startswith(prefixes)}


def model_identities(base_url: str, model_names: list[str]) -> dict:
    """
    Resolve mutable Ollama names; an unresolved tag cannot certify reuse.
    """
    try:
        with urllib.request.urlopen(base_url.rstrip("/") + "/api/tags", timeout=5) as response:
            installed = json.loads(response.read().decode("utf-8")).get("models") or []
    except (OSError, ValueError):
        installed = []
    identities = {}
    for requested in model_names:
        requested = requested.removeprefix("ollama/")
        aliases = {requested, requested + ":latest"} if ":" not in requested else {requested}
        resolved = next((entry.get("digest") for entry in installed
                         if entry.get("name") in aliases or entry.get("model") in aliases), None)
        identities[requested] = {"digest": resolved, "verified": bool(resolved)}
    return identities


def execution_identity(paper_dir: Path, root: Path, *, model_names: list[str], base_url: str,
                       configuration: dict, effective_limits: dict) -> dict:
    """
    Hash shared inputs once per execution, then add field dependencies locally.
    """
    manifest_path = paper_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    files = [path for path in paper_dir.rglob("*") if path.is_file() and
             (path.name in {"manifest.json", "text.txt", "metadata.json", "sections.json", "chunks.json", "chunks.jsonl"}
              or path.relative_to(paper_dir).parts[0] in {"tables", "figures", "sections"})]
    source_identity = {str(path.relative_to(paper_dir)): file_hash(path) for path in sorted(files)}
    code_files = [path for folder in ("agents", "rag_pipeline", "llms", "ingestion_pipeline")
                  for path in (root / folder).rglob("*") if path.suffix in {".py", ".yaml"}]
    requirements = root / "requirements.txt"
    if requirements.exists():
        code_files.append(requirements)
    code_identity = {str(path.relative_to(root)): file_hash(path) for path in sorted(code_files)}
    versions = {}
    for package in ("crewai", "pydantic", "chromadb", "transformers", "torch", "sentence-transformers"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    models = model_identities(base_url, model_names)
    identity = {"version": 2, "source": source_identity, "code": code_identity,
                "pdf_sha256": (manifest.get("document") or {}).get("source_sha256"),
                "configuration": configuration, "effective_limits": effective_limits,
                "environment": execution_environment(), "models": models, "packages": versions,
                "base_url": base_url}
    query_plans = os.environ.get("EXTRACTION_QUERY_PLANS")
    if query_plans:
        identity["frozen_query_plans_sha256"] = file_hash(Path(query_plans))
    if any(not identity.get("verified") for identity in models.values()):
        identity["unverified_model_execution_nonce"] = time.time_ns()
    return {"fingerprint": canonical_hash(identity), "contract": identity}
