"""
Generate initial A/B plans from one PDF, without requiring previous outputs.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from .common import digest, file_digest, load_manifest, read_json
from .experiments import (CONTROLLED_ENVIRONMENT, _ENVIRONMENT_PREFIXES, _code_identity, _model_identities,
                          _package_identity, _run_lock, _stream_command, _write_json, _indexed_identity)
from .retrieval import freeze_queries


def bootstrap(manifest_path: Path, output: Path, *, model: str | None = None,
              base_url: str = "http://ollama:11434", resume: bool = False) -> Path:
    manifest = load_manifest(manifest_path)
    if len(manifest["documents"]) != 1:
        raise ValueError("Bootstrap requires exactly one PDF")
    document = manifest["documents"][0]
    pdf, paper = Path(document["pdf"]), Path(document["paper_dir"])
    if file_digest(pdf) != document["source_sha256"]:
        raise ValueError("PDF changed since preparation")
    model = model or manifest["schema"].get("model")
    if not model:
        raise ValueError("Specify --model or a model in the schema")
    environment = dict(os.environ)
    environment.update(CONTROLLED_ENVIRONMENT)
    environment.update(OLLAMA_MODEL=model, OLLAMA_BASE_URL=base_url,
                       EXTRACTION_EXTRACTOR_MODE="dual")
    environment.pop("EXTRACTION_QUERY_PLANS", None)
    environment.setdefault("OLLAMA_NUM_CTX", "16384")
    identity = {"manifest_sha256": digest(manifest), "model": model, "base_url": base_url,
                "code": _code_identity(), "packages": _package_identity(),
                "models": _model_identities(base_url, [model, environment.get("OLLAMA_VLM_MODEL", "qwen3-vl:30b")]),
                "environment": {k: v for k, v in environment.items()
                                if k.startswith(_ENVIRONMENT_PREFIXES) or k == "SKIP_CONTEXT_SELFTEST"}}
    if output.exists() and not resume:
        raise ValueError("Reference output exists; use --resume or a new work directory")
    output.mkdir(parents=True, exist_ok=True)
    with _run_lock(output):
        contract = output / "bootstrap_contract.json"
        if resume:
            if not contract.exists() or read_json(contract) != identity or not all(identity["models"].values()):
                raise ValueError("Cannot resume: missing or changed inputs, code, environment or model identities")
        _write_json(contract, identity)
        _write_json(output / "schema_used.json", manifest["schema"])
        target = output / document["document_id"]
        target.mkdir(exist_ok=True)
        source = {"source_sha256": document["source_sha256"], "source_path": str(pdf.resolve()),
                  "document_id": document["document_id"], "execution_status": "processing"}
        _write_json(target / "source_document.json", source)
        stages = [
            ("ingestion", [sys.executable, "-m", "ingestion_pipeline.run_ingestion_pipeline", str(pdf)]),
            ("rag", [sys.executable, "-m", "rag_pipeline.run_rag_pipeline", "--paper-dir", str(paper)]),
            ("extraction", [sys.executable, "-m", "agents.crew_pipeline", "--paper-dir", str(paper),
                "--schema", str(output / "schema_used.json"), "--output-dir", str(target),
                "--model", model, "--base-url", base_url, "--retrieval-mode", "hybrid", "--extractor-mode", "dual"]),
        ]
        for stage, command in stages:
            if stage == "extraction":
                indexed = _indexed_identity(paper, document["source_sha256"])
            print(f"Bootstrap: {stage}", flush=True)
            if _stream_command(command, target / f"{stage}.log", environment):
                _write_json(target / "source_document.json", {**source, "execution_status": stage + "_failed"})
                raise ValueError(f"Bootstrap {stage} failed; see {target / (stage + '.log')}")
        query_dir = output / "queries"
        if query_dir.exists():

            # A resumed extraction may have updated plans; preserve previous query snapshots.
            import uuid
            query_dir = output / ("queries_" + uuid.uuid4().hex[:8])
        freeze_queries(manifest_path, output, query_dir)
        query_record = read_json(query_dir / "queries_manifest.json")["documents"][0]
        _write_json(output / "run_config.json", {**identity, "configuration": "dual",
            "planning_mode": "model_generated", "queries_dir": str(query_dir),
            "documents": [{"document_id": document["document_id"], "source_sha256": document["source_sha256"],
                           "query_sha256": query_record["query_sha256"], "indexed_evidence": indexed}]})
        _write_json(target / "source_document.json", {**source, "execution_status": "completed",
                    "final_response_sha256": file_digest(target / "final_response.json")})

    # Each model generates its own plans; fixed-plan ablations use a selected snapshot later.
    return output


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model")
    parser.add_argument("--base-url", default="http://ollama:11434")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    try:
        print(bootstrap(args.manifest, args.output, model=args.model, base_url=args.base_url, resume=args.resume))
        return 0
    except (OSError, ValueError) as exc:
        print(f"Bootstrap error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
