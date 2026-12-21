import json
import contextlib
import fcntl
import mimetypes
import shutil
import zipfile
import tempfile
from pathlib import Path
from typing import Optional

from fastapi.responses import JSONResponse, FileResponse

from fastapi import APIRouter, Depends, HTTPException, UploadFile, File, Form, Query
from starlette.background import BackgroundTask
from sqlalchemy.orm import Session
from pydantic import ValidationError

from .. import config
from ..db import get_db
from ..models import Project, Run, Document
from ..orchestrator import orchestrator
from ..schemas import ExtractSchemaIn, RunOut, RunSummaryOut, DocumentOut
from .. import results as results_mod
from ..uploads import save_upload, UploadLimitError
from ..runtime_contract import is_exportable

router = APIRouter(prefix="/api", tags=["runs"])


@contextlib.contextmanager
def _document_lock(agents_out_dir: Path):
    agents_out_dir.mkdir(parents=True, exist_ok=True)
    lock_root = agents_out_dir.parent / ".locks"
    lock_root.mkdir(parents=True, exist_ok=True)
    lock_path = lock_root / f"{agents_out_dir.name}.document.lock"
    with open(lock_path, "a+", encoding="utf-8") as lock_file:
        fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)



def _run_to_out(run: Run) -> RunOut:
    return RunOut(
        id=run.id, project_id=run.project_id, name=run.name, status=run.status,
        model_name=run.model_name, base_url=run.base_url,
        created_at=run.created_at.isoformat(),
        started_at=run.started_at.isoformat() if run.started_at else None,
        finished_at=run.finished_at.isoformat() if run.finished_at else None,
        schema=json.loads(run.schema_json),
        documents=[DocumentOut.model_validate(d) for d in run.documents],
    )


@router.get("/projects/{project_id}/runs", response_model=list[RunSummaryOut])
def list_runs(project_id: str, db: Session = Depends(get_db)):
    project = db.get(Project, project_id)
    if not project:
        raise HTTPException(404, "Project not found.")
    out = []
    for run in project.runs:
        docs = run.documents
        out.append(RunSummaryOut(
            id=run.id, project_id=project_id, name=run.name, status=run.status,
            created_at=run.created_at.isoformat(),
            document_count=len(docs),
            done_count=sum(1 for d in docs if d.status == "done"),
            failed_count=sum(1 for d in docs if d.status == "failed"),
        ))
    return out


@router.post("/projects/{project_id}/runs", response_model=RunOut, status_code=201)
async def create_run(
    project_id: str,
    name: str = Form(...),
    extraction_schema_json: str = Form(..., alias="schema"),
    model_name: Optional[str] = Form(None),
    base_url: Optional[str] = Form(None),
    files: list[UploadFile] = File(...),
    db: Session = Depends(get_db),
):
    project = db.get(Project, project_id)
    if not project:
        raise HTTPException(404, "Project not found.")

    if not files:
        raise HTTPException(400, "At least one PDF file is required.")

    try:
        schema_payload = json.loads(extraction_schema_json)
        if not isinstance(schema_payload, dict):
            raise ValueError("Schema must be a JSON object.")
        validated = ExtractSchemaIn(**schema_payload)
    except (ValueError, TypeError, ValidationError) as e:
        raise HTTPException(422, f"Invalid extraction schema for this run: {e}")

    for f in files:
        if not (f.filename or "").lower().endswith(".pdf"):
            raise HTTPException(400, f"'{f.filename}' is not a PDF file.")

    resolved_model = (getattr(validated, "model", None) or model_name or getattr(validated, "model_name", None) or config.DEFAULT_MODEL_NAME).strip()
    if not config.is_supported_ollama_model(resolved_model):
        raise HTTPException(422, f"Unsupported Ollama model '{resolved_model}'. Choose one of the models exposed by /api/config.")
    validated.model = resolved_model
    validated.model_name = resolved_model
    resolved_base_url = config.resolve_ollama_base_url(base_url)

    run = Run(
        project_id=project_id,
        name=name.strip() or "Untitled run",
        status="created",
        model_name=resolved_model,
        base_url=resolved_base_url,
        schema_json=json.dumps(validated.model_dump(), ensure_ascii=False, indent=2),
    )
    db.add(run)
    db.commit()
    db.refresh(run)

    run_dir = config.run_dir(project_id, run.id)
    run_dir.mkdir(parents=True, exist_ok=True)
    config.run_collection_dir(project_id, run.id).mkdir(parents=True, exist_ok=True)
    config.run_agents_dir(project_id, run.id).mkdir(parents=True, exist_ok=True)
    config.run_schema_path(project_id, run.id).write_text(run.schema_json, encoding="utf-8")

    max_bytes = config.MAX_UPLOAD_MB * 1024 * 1024
    remaining_bytes = config.MAX_UPLOAD_TOTAL_MB * 1024 * 1024
    documents = []
    used_slugs = set()
    try:
        for i, f in enumerate(files):
            base_slug = config.slugify_filename(f.filename or f"document_{i + 1}")
            slug = base_slug
            suffix = 2
            while slug in used_slugs:
                slug = f"{base_slug}_{suffix}"
                suffix += 1
            used_slugs.add(slug)

            document = Document(
                run_id=run.id, position=i,
                original_filename=f.filename or f"document_{i + 1}.pdf",
                slug=slug,
                status="queued", current_stage="queued",
            )
            db.add(document)
            db.flush()  # get document.id without committing yet

            dest = config.document_pdf_path(project_id, run.id, slug)
            try:
                size = await save_upload(f, dest, max_bytes, remaining_bytes=remaining_bytes)
            except UploadLimitError as exc:
                raise HTTPException(413, str(exc)) from exc
            remaining_bytes -= size
            import asyncio
            def validate_pdf():
                import fitz
                with fitz.open(dest) as pdf:
                    if not pdf.is_pdf or pdf.page_count < 1 or pdf.needs_pass:
                        raise ValueError("PDF must be readable and contain at least one page.")
            try:
                await asyncio.to_thread(validate_pdf)
            except Exception as exc:
                raise HTTPException(422, f"'{f.filename}' is not a readable PDF: {exc}") from exc
            document.file_size_bytes = size
            documents.append(document)

        db.commit()
        db.refresh(run)
    except HTTPException:
        db.rollback()
        import shutil
        shutil.rmtree(config.run_dir(project_id, run.id), ignore_errors=True)
        db.delete(run)
        db.commit()
        raise
    except Exception as exc:
        db.rollback()
        import shutil
        shutil.rmtree(config.run_dir(project_id, run.id), ignore_errors=True)
        db.delete(run)
        db.commit()
        raise HTTPException(500, f"Could not create the run or save the uploaded PDFs: {exc}") from exc

    orchestrator.start()
    for document in documents:
        orchestrator.enqueue(project_id, run.id, document.id)

    return _run_to_out(run)


@router.get("/runs/{run_id}", response_model=RunOut)
def get_run(run_id: str, db: Session = Depends(get_db)):
    run = db.get(Run, run_id)
    if not run:
        raise HTTPException(404, "Run not found.")
    return _run_to_out(run)


@router.delete("/runs/{run_id}", status_code=204)
def delete_run(run_id: str, db: Session = Depends(get_db)):
    run = db.get(Run, run_id)
    if not run:
        raise HTTPException(404, "Run not found.")
    project_id = run.project_id
    agents_root = config.run_agents_dir(project_id, run_id)
    with _document_lock(agents_root):
        db.expire_all()
        run = db.get(Run, run_id)
        if not run:
            raise HTTPException(404, "Run not found.")
        active_statuses = {"created", "running"}
        if run.status in active_statuses or any(
            d.status in {"queued", "ingesting", "rag_indexing", "extracting"}
            for d in run.documents
        ):
            raise HTTPException(409, "Cannot delete a run while it is still processing. Wait until it finishes or fails.")
        db.delete(run)
        db.commit()
        import shutil
        shutil.rmtree(config.run_dir(project_id, run_id), ignore_errors=True)
    return None


@router.post("/runs/{run_id}/retry", response_model=RunOut)
def retry_failed(run_id: str, db: Session = Depends(get_db)):
    run = db.get(Run, run_id)
    if not run:
        raise HTTPException(404, "Run not found.")
    failed = [d for d in run.documents if d.status == "failed"]
    for d in failed:
        d.status = "queued"
        d.current_stage = "queued"
        d.stage_error = ""
        db.add(d)
    run.status = "running" if failed else run.status
    if failed:
        run.finished_at = None
    db.add(run)
    db.commit()
    orchestrator.start()
    for d in failed:
        orchestrator.enqueue(run.project_id, run.id, d.id)
    db.refresh(run)
    return _run_to_out(run)


@router.get("/runs/{run_id}/table")
def get_run_table(run_id: str, db: Session = Depends(get_db)):
    run = db.get(Run, run_id)
    if not run:
        raise HTTPException(404, "Run not found.")
    schema = json.loads(run.schema_json)
    documents = [
        {
            "id": d.id, "original_filename": d.original_filename, "slug": d.slug,
            "status": d.status, "current_stage": d.current_stage,
            "stage_error": d.stage_error, "page_count": d.page_count,
            "position": d.position,
        }
        for d in sorted(run.documents, key=lambda x: x.position)
    ]
    table = results_mod.build_table(schema["fields"], documents, run.project_id, run.id)
    table["schema_meta"] = {
        "schema_name": schema.get("schema_name"),
        "version": schema.get("version"),
        "description": schema.get("description"),
    }
    table["run_status"] = run.status
    return table


@router.get("/runs/{run_id}/full/file")
def download_run_full(run_id: str, db: Session = Depends(get_db)):
    """Download the full agent response(s), i.e. the final_response.json artifact(s)."""
    run = db.get(Run, run_id)
    if not run:
        raise HTTPException(404, "Run not found.")

    responses = []
    for document in sorted(run.documents, key=lambda x: x.position):
        path = config.document_agents_out_dir(run.project_id, run_id, document.slug) / "final_response.json"
        if not path.exists():
            continue
        try:
            responses.append({
                "document": document.original_filename,
                "document_slug": document.slug,
                "response": json.loads(path.read_text(encoding="utf-8")),
            })
        except Exception:
            continue

    if not responses:
        raise HTTPException(404, "No full final_response.json is available yet.")

    payload = responses[0]["response"] if len(responses) == 1 else {
        "documents": responses,
    }
    filename = f"{run.name.strip() or run.id}_full.json"
    filename = "".join(ch if ch.isalnum() or ch in "-_." else "_" for ch in filename)
    return JSONResponse(content=payload, headers={"Content-Disposition": f'attachment; filename="{filename}"'})


@router.get("/runs/{run_id}/extraction/file")
def download_run_extraction(run_id: str, db: Session = Depends(get_db)):
    """Download the final schema-driven extraction JSON for the whole run."""
    run = db.get(Run, run_id)
    if not run:
        raise HTTPException(404, "Run not found.")
    schema = json.loads(run.schema_json)
    documents = []
    for document in sorted(run.documents, key=lambda x: x.position):
        path = config.document_agents_out_dir(run.project_id, run_id, document.slug) / "extraction.json"
        if not path.exists():
            continue
        try:
            documents.append(json.loads(path.read_text(encoding="utf-8")))
        except Exception:
            continue
    if not documents:
        raise HTTPException(404, "No final extraction JSON is available yet.")
    if len(documents) == 1:
        payload = documents[0]
    else:
        payload = {
            "schema_name": schema.get("schema_name"),
            "schema_version": schema.get("version"),
            "documents": documents,
        }
    filename = f"{run.name.strip() or run.id}_final_extraction.json"
    filename = "".join(ch if ch.isalnum() or ch in "-_." else "_" for ch in filename)
    return JSONResponse(content=payload, headers={"Content-Disposition": f'attachment; filename="{filename}"'})



def _safe_run_file(run: Run, relative_path: str) -> Path:
    root = config.run_dir(run.project_id, run.id).resolve()
    rel = Path(relative_path)
    if rel.is_absolute() or ".." in rel.parts:
        raise HTTPException(400, "Invalid run file path.")
    path = (root / rel).resolve()
    try:
        path.relative_to(root)
    except ValueError:
        raise HTTPException(400, "Invalid run file path.")
    if not path.is_file():
        raise HTTPException(404, "Run file not found.")
    return path


@router.get("/runs/{run_id}/files")
def list_run_files(run_id: str, offset: int = Query(0, ge=0), limit: int = Query(500, ge=1, le=20000), db: Session = Depends(get_db)):
    run = db.get(Run, run_id)
    if not run:
        raise HTTPException(404, "Run not found.")
    root = config.run_dir(run.project_id, run.id).resolve()
    if not root.is_dir():
        return {"run_id": run.id, "files": []}
    files = []
    for path in root.rglob("*"):
        if not path.is_file() or not is_exportable(path, root):
            continue
        try:
            rel = path.relative_to(root).as_posix()
        except ValueError:
            continue
        try:
            stat = path.stat()
        except FileNotFoundError:
            continue
        files.append({
            "path": rel,
            "name": path.name,
            "size_bytes": stat.st_size,
            "media_type": mimetypes.guess_type(path.name)[0] or "application/octet-stream",
            "modified_at": stat.st_mtime,
        })
    files.sort(key=lambda item: (item["modified_at"], item["path"]), reverse=True)
    return {"run_id": run.id, "files": files[offset:offset + limit], "total": len(files), "offset": offset, "limit": limit}


@router.get("/runs/{run_id}/files/{file_path:path}")
def download_run_file(run_id: str, file_path: str, db: Session = Depends(get_db)):
    run = db.get(Run, run_id)
    if not run:
        raise HTTPException(404, "Run not found.")
    path = _safe_run_file(run, file_path)
    media_type = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
    return FileResponse(path, media_type=media_type, filename=path.name)


@router.get("/runs/{run_id}/archive.zip")
def download_run_archive(run_id: str, db: Session = Depends(get_db)):
    run = db.get(Run, run_id)
    if not run:
        raise HTTPException(404, "Run not found.")
    root = config.run_dir(run.project_id, run.id).resolve()
    if not root.is_dir():
        raise HTTPException(404, "Run directory not found.")

    temp_dir = config.DATA_DIR / ".archives"
    temp_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(prefix=f"{run.id}_", suffix=".zip", dir=temp_dir, delete=False) as stream:
        archive_path = Path(stream.name)
    try:
        with zipfile.ZipFile(archive_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
            has_run_extraction = False
            for path in sorted(root.rglob("*")):
                if path.is_file() and is_exportable(path, root):
                    rel = path.relative_to(root).as_posix()
                    if rel == "extraction.json":
                        has_run_extraction = True
                    zf.write(path, rel)

            if not has_run_extraction:
                aggregate = []
                for path in sorted(root.glob("outputs/*/extraction.json")):
                    try:
                        payload = json.loads(path.read_text(encoding="utf-8"))
                        if isinstance(payload, dict):
                            payload = dict(payload)
                            payload["document"] = path.parent.name
                        aggregate.append(payload)
                    except Exception:
                        continue
                if aggregate:
                    zf.writestr("extraction.json", json.dumps({"documents": aggregate}, ensure_ascii=False, indent=2))
        filename = f"{run.name.strip() or run.id}_all_files.zip"
        filename = "".join(ch if ch.isalnum() or ch in "-_." else "_" for ch in filename)
        return FileResponse(
            archive_path,
            media_type="application/zip",
            filename=filename,
            headers={"Content-Disposition": f'attachment; filename="{filename}"'},
            background=BackgroundTask(archive_path.unlink, missing_ok=True),
        )
    except Exception:
        archive_path.unlink(missing_ok=True)
        raise
