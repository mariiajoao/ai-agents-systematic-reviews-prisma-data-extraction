"""
Small, dependency-free helpers shared by the evaluation commands.
"""
from __future__ import annotations

import csv
import hashlib
import json
import random
from pathlib import Path
from typing import Any


def digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     ensure_ascii=False).encode("utf-8")).hexdigest()


def file_digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_csv(path: Path, columns: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def portable_path(path: Path) -> str:
    resolved = path.resolve()
    try:
        return str(resolved.relative_to(Path.cwd()))
    except ValueError:
        return str(resolved)


def load_manifest(path: Path) -> dict:
    manifest = read_json(path)
    if manifest.get("version") != 1 or digest(manifest.get("schema")) != manifest.get("schema_sha256"):
        raise ValueError("Invalid manifest version or schema identity")
    ids = [doc["document_id"] for doc in manifest["documents"]]
    hashes = [doc["source_sha256"] for doc in manifest["documents"]]
    if not ids or len(ids) != len(set(ids)) or len(hashes) != len(set(hashes)):
        raise ValueError("Document IDs and PDF identities must be unique and nonempty")
    return manifest


def discover_documents(manifest: dict, run_dir: Path) -> dict[str, Path]:
    """
    Bind outputs to PDF content, independently of host/container path names.
    """
    if not run_dir.is_dir():
        raise ValueError(f"Run directory does not exist: {run_dir}")
    snapshot = run_dir / "schema_used.json"
    if not snapshot.is_file() or digest(read_json(snapshot)) != manifest["schema_sha256"]:
        raise ValueError("Run schema differs from the evaluation manifest, or snapshot is missing")
    by_hash = {doc["source_sha256"]: doc["document_id"] for doc in manifest["documents"]}
    result = {}
    for identity in sorted(run_dir.glob("*/source_document.json")):
        source = read_json(identity)
        doc_id = by_hash.get(source.get("source_sha256"))
        if doc_id:
            if doc_id in result:
                raise ValueError(f"Multiple output directories refer to document {doc_id}")
            result[doc_id] = identity.parent
    return result


def final_fields(document_dir: Path) -> dict[str, dict]:
    """
    Prefer current field checkpoints, never history or intermediate candidates.
    """
    result = {}
    for path in sorted(document_dir.glob("fields/*/field_final.json")):
        field = read_json(path)
        name = field["field_name"]
        if name in result:
            raise ValueError(f"Duplicate current field result: {name}")
        result[name] = field
    aggregate = document_dir / "final_response.json"
    if aggregate.is_file():
        for field in read_json(aggregate).get("final_fields", []):
            result.setdefault(field["field_name"], field)
    return result


def copy_gold(manifest_path: Path, gold_path: Path, output_path: Path) -> Path:
    """
    Project a corpus gold CSV onto a preselected subset without re-annotation.
    """
    manifest = load_manifest(manifest_path)
    expected = {(doc["document_id"], field["field_name"]) for doc in manifest["documents"]
                for field in manifest["schema"]["fields"]}
    if output_path.exists():
        raise ValueError("Target gold CSV already exists; preserve the existing reference")
    selected, seen = [], set()
    for row in read_csv(gold_path):
        key = row["document_id"], row["field_name"]
        if key in seen:
            raise ValueError(f"Duplicate source gold row: {key}")
        seen.add(key)
        if key in expected:
            selected.append(row)
    if {tuple(row[key] for key in ("document_id", "field_name")) for row in selected} != expected:
        raise ValueError("Source gold does not cover all selected document/field pairs")
    write_csv(output_path, list(selected[0]), selected)
    return output_path


def prepare(pdf_dir: Path, schema_path: Path, output_dir: Path, *,
            document_ids: list[str] | None = None, sample_documents: int | None = None,
            seed: int = 42) -> Path:
    """
    Create a corpus manifest and empty gold templates; do not infer answers.
    """
    schema = read_json(schema_path)
    fields = schema.get("fields")
    if not isinstance(fields, list) or not fields:
        raise ValueError("Schema must contain a nonempty fields list")
    names = [field.get("field_name") for field in fields]
    if any(not isinstance(name, str) or not name.strip() for name in names) or len(names) != len(set(names)):
        raise ValueError("Schema field names must be nonempty and unique")
    single_pdf = pdf_dir.is_file() and pdf_dir.suffix.lower() == ".pdf"
    if not single_pdf and not pdf_dir.is_dir():
        raise ValueError(f"PDF file or directory does not exist: {pdf_dir}")
    pdfs = [pdf_dir] if single_pdf else sorted(path for path in pdf_dir.rglob("*") if path.is_file() and path.suffix.lower() == ".pdf")
    if not pdfs:
        raise ValueError("No PDFs found")
    if output_dir.exists():
        raise ValueError("Preparation directory already exists; use a new directory to preserve annotations")
    counts = {stem: sum(path.stem == stem for path in pdfs) for stem in {path.stem for path in pdfs}}
    documents = []
    seen_hashes = set()
    for pdf in pdfs:
        sha = file_digest(pdf)
        if sha in seen_hashes:
            raise ValueError(f"Duplicate PDF content: {pdf}; duplicate reports are not independent cases")
        seen_hashes.add(sha)
        pages = None
        try:
            import fitz  # Optional; never needed for scoring.
            with fitz.open(pdf) as document:
                pages = len(document)
        except ImportError:
            pass
        doc_id = pdf.stem if counts[pdf.stem] == 1 else f"{pdf.stem}_{sha[:8]}"
        documents.append({"document_id": doc_id, "pdf": portable_path(pdf),
                          "paper_dir": portable_path(pdf.with_suffix("")),
                          "source_sha256": sha, "pages": pages, "bytes": pdf.stat().st_size})
    if document_ids:
        unknown = set(document_ids) - {doc["document_id"] for doc in documents}
        if unknown:
            raise ValueError(f"Unknown requested document IDs: {sorted(unknown)}")
        documents = [doc for doc in documents if doc["document_id"] in document_ids]
    if sample_documents is not None:
        if document_ids or sample_documents < 1 or sample_documents > len(documents):
            raise ValueError("A random document subset must have size 1..corpus size and cannot be combined with --document")
        selected_ids = {doc["document_id"] for doc in random.Random(seed).sample(documents, sample_documents)}
        documents = [doc for doc in documents if doc["document_id"] in selected_ids]
    manifest = {"version": 1, "schema": schema, "schema_sha256": digest(schema),
                "documents": documents,
                "sampling": {"method": "single_pdf" if single_pdf else "random_without_replacement" if sample_documents is not None else "selected_ids" if document_ids else "all",
                             "seed": seed if sample_documents is not None else None,
                             "corpus_documents": len(pdfs)}}
    rows = [{"document_id": doc["document_id"], "field_name": name}
            for doc in documents for name in names]
    output_dir.mkdir(parents=True)
    write_json(output_dir / "manifest.json", manifest)
    write_json(output_dir / "schema_used.json", schema)
    write_csv(output_dir / "gold.csv", ["document_id", "field_name", "gold_status", "gold_value",
                                       "accepted_values", "notes"], rows)
    write_csv(output_dir / "evidence.csv", ["document_id", "field_name", "evidence_id", "group_id",
                                           "quote", "page", "source_file", "notes"],
              [dict(row, evidence_id="ev1", group_id="g1") for row in rows])
    write_csv(output_dir / "dataset.csv", ["document_id", "pdf", "pages", "bytes", "source_sha256"], documents)
    write_json(output_dir / "dataset_summary.json", {
        "documents": len(documents), "fields": len(names), "expected_cases": len(rows),
        "pages": sum(doc["pages"] or 0 for doc in documents),
        "documents_with_page_count": sum(doc["pages"] is not None for doc in documents),
    })
    return output_dir / "manifest.json"
