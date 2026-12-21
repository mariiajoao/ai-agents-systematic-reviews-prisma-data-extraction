from __future__ import annotations

import json
import re
import shutil
import tempfile
import zipfile
from pathlib import Path
from typing import Any, Dict, Iterable, Optional

from . import config
from .runtime_contract import INTERNAL_DIRECTORIES, extraction_completion


class ImportArchiveError(ValueError):
    pass


def _safe_slug(value: str) -> str:
    value = Path(value).stem
    value = re.sub(r"[^a-zA-Z0-9_-]+", "_", value).strip("_")
    return value or "document"


def _read_json(path: Path) -> Optional[Dict[str, Any]]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def _locate(root: Path, name: str, want_dir: bool) -> Optional[Path]:
    exact = root / name
    if (exact.is_dir() if want_dir else exact.is_file()):
        return exact
    matches = []
    for p in root.rglob(name):
        if (p.is_dir() if want_dir else p.is_file()):
            matches.append(p)
    if not matches:
        return None
    matches.sort(key=lambda p: len(p.relative_to(root).parts))
    return matches[0]


def _validate_zip(zf: zipfile.ZipFile) -> None:
    infos = zf.infolist()
    if len(infos) > 20000:
        raise ImportArchiveError("The archive contains too many files.")
    max_uncompressed = int(config.MAX_IMPORT_UNPACK_MB * 1024 * 1024)
    total = 0
    root = Path(tempfile.gettempdir()).anchor
    for info in infos:
        name = info.filename.replace("\\", "/")
        if not name or name.endswith("/"):
            continue
        parts = Path(name).parts
        if name.startswith("/") or ".." in parts:
            raise ImportArchiveError("The ZIP contains an unsafe path.")

        # Reject Unix symlinks stored in ZIP metadata.
        mode = (info.external_attr >> 16) & 0o170000
        if mode == 0o120000:
            raise ImportArchiveError("The ZIP contains a symbolic link, which is not supported.")
        total += max(0, info.file_size)
        if total > max_uncompressed:
            raise ImportArchiveError(
                f"The uncompressed archive is larger than {config.MAX_IMPORT_UNPACK_MB} MB."
            )


def _field_names_from_payload(payload: Any) -> list[str]:
    names: list[str] = []
    if not isinstance(payload, dict):
        return names

    fields = payload.get("fields")
    if isinstance(fields, dict):
        names.extend(str(k) for k in fields.keys())
    elif isinstance(fields, list):
        for item in fields:
            if isinstance(item, dict) and item.get("field_name"):
                names.append(str(item["field_name"]))

    documents = payload.get("documents")
    if isinstance(documents, list):
        for item in documents:
            names.extend(_field_names_from_payload(item))

    final_fields = payload.get("final_fields")
    if isinstance(final_fields, list):
        for item in final_fields:
            if isinstance(item, dict) and item.get("field_name"):
                names.append(str(item["field_name"]))

    return names


def _collect_schema_metadata(root_extraction: Optional[Path], output_dirs: Iterable[Path]) -> Dict[str, Any]:
    root_payload = _read_json(root_extraction) if root_extraction else None
    field_names: list[str] = []
    if root_payload:
        field_names.extend(_field_names_from_payload(root_payload))

    schema_name = "Imported extraction"
    version = "1.0"
    description = ""
    model_name = "qwen2.5:14b"
    preserved_fields: list[dict[str, Any]] = []

    if root_payload:
        schema_name = str(root_payload.get("schema_name") or root_payload.get("name") or schema_name)
        version = str(root_payload.get("schema_version") or root_payload.get("version") or version)
        description = str(root_payload.get("description") or "")
        model_name = str(root_payload.get("model_name") or root_payload.get("model") or model_name)

    # Prefer the schema-rich task_1_plan.json when importing a completed run.
    for out_dir in output_dirs:
        plan_payload = _read_json(out_dir / "task_1_plan.json")
        if plan_payload and isinstance(plan_payload.get("fields"), list):
            if not preserved_fields:
                preserved_fields = [
                    item for item in plan_payload["fields"]
                    if isinstance(item, dict) and item.get("field_name")
                ]
            field_names.extend(_field_names_from_payload(plan_payload))
            schema_name = str(plan_payload.get("schema_name") or schema_name)
            version = str(plan_payload.get("schema_version") or version)
            model_name = str(plan_payload.get("model_name") or plan_payload.get("model") or model_name)
            description = str(plan_payload.get("description") or description)

        for filename in ("final_response.json", "extraction.json"):
            payload = _read_json(out_dir / filename)
            if payload:
                field_names.extend(_field_names_from_payload(payload))
                schema_name = str(payload.get("schema_name") or schema_name)
                version = str(payload.get("schema_version") or version)
                model_name = str(payload.get("model_name") or payload.get("model") or model_name)

    unique: list[str] = []
    seen = set()
    for name in field_names:
        if name not in seen:
            seen.add(name)
            unique.append(name)

    if not unique:
        raise ImportArchiveError("Could not determine any extraction fields from extraction.json or the output artifacts.")

    if preserved_fields:
        allowed_keys = {"field_name", "description", "normalisation_rules", "validation_constraints", "priority_level", "evidence_preference", "depends_on"}
        preserved_fields = [{key: value for key, value in field.items() if key in allowed_keys} for field in preserved_fields]
        by_name = {str(item["field_name"]): item for item in preserved_fields}
        ordered_fields = [by_name[name] for name in unique if name in by_name]
        ordered_fields.extend(
            {
                "field_name": name,
                "description": "",
                "normalisation_rules": "",
                "validation_constraints": {"type": "string", "required": True},
                "priority_level": "standard",
                "evidence_preference": "auto",
                "depends_on": [],
            }
            for name in unique if name not in by_name
        )
    else:
        ordered_fields = [
            {
                "field_name": name,
                "description": "",
                "normalisation_rules": "",
                "validation_constraints": {"type": "string", "required": True},
                "priority_level": "standard",
                "evidence_preference": "auto",
                "depends_on": [],
            }
            for name in unique
        ]

    return {
        "schema_name": schema_name,
        "model_name": model_name,
        "version": version,
        "description": description,
        "fields": ordered_fields,
    }


def _find_pdfs(pdfs_dir: Path) -> Dict[str, Path]:
    # Relative paths preserve duplicate filenames and case-insensitive extensions.
    return {path.relative_to(pdfs_dir).as_posix(): path
            for path in sorted(pdfs_dir.rglob("*"))
            if path.is_file() and path.suffix.lower() == ".pdf"}


def _match_document_pdf(out_dir: Path, pdfs: Dict[str, Path], digest_cache: Optional[Dict[Path, str]] = None) -> Optional[Path]:
    """
    Resolve identities, never guess by stripping output-directory suffixes.
    """
    payload = _read_json(out_dir / "final_response.json") or _read_json(out_dir / "extraction.json") or {}
    metadata = payload.get("metadata") if isinstance(payload.get("metadata"), dict) else {}
    source_record = _read_json(out_dir / "source_document.json") or {}
    if source_record.get("source_sha256") and metadata.get("source_sha256") and source_record["source_sha256"] != metadata["source_sha256"]:
        raise ImportArchiveError(f"Current source and final result have different PDF digests for '{out_dir.name}'.")
    metadata = {**source_record, **metadata}
    paper_id = metadata.get("paper_id") or payload.get("document")
    source_path = metadata.get("source_pdf") or metadata.get("pdf_path") or metadata.get("source_path")
    declared_digest = metadata.get("source_sha256")
    unique = list(dict.fromkeys(pdfs.values()))
    digest_cache = digest_cache if digest_cache is not None else {}
    def digest(pdf: Path) -> str:
        from ingestion_pipeline.contracts import file_sha256
        if pdf not in digest_cache:
            digest_cache[pdf] = file_sha256(pdf)
        return digest_cache[pdf]
    if declared_digest:
        matching = [pdf for pdf in unique if digest(pdf) == declared_digest]
        if len(matching) == 1:
            return matching[0]
        if len(matching) > 1:

            # Identical duplicated PDFs are equivalent sources; deterministic order.
            return sorted(matching)[0]
        raise ImportArchiveError(f"No PDF with the declared source digest for '{out_dir.name}' was found.")
    identities = {str(paper_id)} if paper_id else set()
    if source_path:
        identities.add(Path(str(source_path)).stem)

    # A bundled manifest is usable only after the source name is unambiguous.
    # Never choose the first of several same-named PDFs from different folders.
    matching = [pdf for pdf in unique if pdf.stem in identities]
    if not matching:
        matching = [pdf for pdf in unique if _safe_slug(pdf.name) == _safe_slug(out_dir.name)]
    if len(matching) == 1:
        manifest = _read_json(matching[0].parent / matching[0].stem / "manifest.json") or {}
        document = manifest.get("document") or {}
        manifest_digest = document.get("source_sha256") if isinstance(document, dict) else None
        if manifest_digest:
            if digest(matching[0]) != manifest_digest:
                raise ImportArchiveError(f"Bundled ingestion source digest does not match the PDF for '{out_dir.name}'.")
        return matching[0]
    if len(matching) > 1:
        raise ImportArchiveError(f"Ambiguous source identity for '{out_dir.name}'; include source_sha256 or a document manifest.")
    return None


def import_archive_contents(archive: Path, run_dir: Path) -> Dict[str, Any]:
    """
    Validate and import a terminal-produced archive into one site run directory.
    """
    config.ensure_dirs()
    temp_root = Path(tempfile.mkdtemp(prefix="extraction_import_", dir=str(config.DATA_DIR)))
    try:
        with zipfile.ZipFile(archive, "r") as zf:
            _validate_zip(zf)
            bad = zf.testzip()
            if bad:
                raise ImportArchiveError(f"The ZIP is corrupted (first bad file: {bad}).")
            zf.extractall(temp_root)

        outputs_dir = _locate(temp_root, "outputs", True)
        batch_layout = False
        document_markers = {"source_document.json", "final_response.json", "extraction.json", "task_1_plan.json", "field_failures.json"}
        if outputs_dir is None:
            candidates = {schema_path.parent for schema_path in temp_root.rglob("schema_used.json")
                          if any(child.is_dir() and any((child / marker).is_file() for marker in document_markers)
                                 for child in schema_path.parent.iterdir())}
            if len(candidates) > 1:
                raise ImportArchiveError("The ZIP contains several batch runs; import one run at a time.")
            outputs_dir = next(iter(candidates), None)
            batch_layout = outputs_dir is not None
        pdfs_dir = _locate(temp_root, "pdfs", True) or temp_root
        if not outputs_dir:
            raise ImportArchiveError(
                "The ZIP must contain outputs/ or one batch directory with schema_used.json and document artifacts, plus the source PDFs."
            )
        aggregate_candidates = [temp_root / "extraction.json", outputs_dir.parent / "extraction.json"]
        if batch_layout:
            aggregate_candidates.insert(0, outputs_dir / "extraction.json")
        extraction_path = next((path for path in aggregate_candidates if path.is_file()), None)

        output_dirs = [p for p in sorted(outputs_dir.iterdir())
                       if p.is_dir() and p.name not in INTERNAL_DIRECTORIES and not p.name.startswith(".")
                       and (not batch_layout or any((p / marker).is_file() for marker in document_markers))]
        if not output_dirs:
            raise ImportArchiveError("The outputs/ directory does not contain any document output directories.")

        pdfs = _find_pdfs(pdfs_dir)
        if not pdfs:
            raise ImportArchiveError("The pdfs/ directory does not contain any PDF files.")

        original_schema = _locate(temp_root, "extract.json", False) or _locate(temp_root, "schema_used.json", False)
        schema = _read_json(original_schema) if original_schema else None
        if not schema or not isinstance(schema.get("fields"), list) or not schema["fields"]:
            schema = _collect_schema_metadata(extraction_path, output_dirs)
        schema["model_name"] = schema.get("model") or schema.get("model_name") or config.DEFAULT_MODEL_NAME
        expected_names = [field["field_name"] for field in schema["fields"] if isinstance(field, dict) and field.get("field_name")]

        run_dir.mkdir(parents=True, exist_ok=True)

        for source in sorted(temp_root.iterdir()):
            destination = run_dir / source.name
            if destination.exists():
                if destination.is_dir():
                    shutil.rmtree(destination)
                else:
                    destination.unlink()
            if source.is_dir():
                shutil.copytree(source, destination)
            else:
                shutil.copy2(source, destination)

        target_outputs = run_dir / "outputs"
        target_pdfs = run_dir / "pdfs" / config.PDF_COLLECTION_DIR
        target_outputs.mkdir(parents=True, exist_ok=True)
        target_pdfs.mkdir(parents=True, exist_ok=True)

        if outputs_dir.resolve() != target_outputs.resolve():
            for child in output_dirs:
                dest = target_outputs / child.name
                if dest.exists():
                    shutil.rmtree(dest)
                shutil.copytree(child, dest)

        # Preserve the supplied run-level extraction artifact and create the schema file expected by the website from its dynamic field list.
        if extraction_path:
            shutil.copy2(extraction_path, run_dir / "extraction.json")
        else:
            aggregate = [_read_json(out_dir / "extraction.json") or _read_json(out_dir / "final_response.json")
                         for out_dir in output_dirs]
            (run_dir / "extraction.json").write_text(
                json.dumps({"documents": [payload for payload in aggregate if payload]}, ensure_ascii=False, indent=2), encoding="utf-8")
        (run_dir / "extract.json").write_text(
            json.dumps(schema, ensure_ascii=False, indent=2), encoding="utf-8"
        )

        imported_docs = []
        used_slugs = set()
        digest_cache: Dict[Path, str] = {}
        for out_dir in output_dirs:
            slug = _safe_slug(out_dir.name)
            if slug in used_slugs:
                raise ImportArchiveError(f"Several output directories have the same normalised name: {slug}")
            used_slugs.add(slug)
            pdf = _match_document_pdf(out_dir, pdfs, digest_cache)
            if pdf is None:
                raise ImportArchiveError(f"No PDF matching output directory '{out_dir.name}' was found.")

            dest_out = target_outputs / slug
            if dest_out.exists():
                shutil.rmtree(dest_out)
            shutil.copytree(out_dir, dest_out)
            shutil.copy2(pdf, target_pdfs / f"{slug}.pdf")

            final_exists = (dest_out / "final_response.json").exists()
            extraction_exists = (dest_out / "extraction.json").exists()
            final_payload = _read_json(dest_out / "final_response.json") or _read_json(dest_out / "extraction.json")
            completed, completion_error = extraction_completion(final_payload, expected_names)
            source_record = _read_json(dest_out / "source_document.json") or {}
            if source_record.get("execution_status") not in {None, "completed"}:
                completed = False
                completion_error = f"Batch document execution state: {source_record['execution_status']}."
            imported_docs.append({
                "slug": slug,
                "original_filename": pdf.name,
                "final_response": final_exists,
                "extraction": extraction_exists,
                "completed": completed,
                "completion_error": completion_error,
            })

        return {"schema": schema, "documents": imported_docs}
    finally:
        shutil.rmtree(temp_root, ignore_errors=True)
