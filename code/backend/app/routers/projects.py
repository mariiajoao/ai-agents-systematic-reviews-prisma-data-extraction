import json
import shutil
from pathlib import Path
import asyncio

from fastapi import APIRouter, Depends, HTTPException, UploadFile, File

from sqlalchemy.orm import Session

from .. import config
from ..db import get_db
from ..models import Project, Run, Document
from ..schemas import ProjectCreate, ProjectOut, RunOut, DocumentOut
from ..import_archive import ImportArchiveError, import_archive_contents
from ..uploads import save_upload, UploadLimitError

router = APIRouter(prefix="/api/projects", tags=["projects"])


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


@router.get("", response_model=list[ProjectOut])
def list_projects(db: Session = Depends(get_db)):
    projects = db.query(Project).order_by(Project.created_at.desc()).all()
    out = []
    for p in projects:
        out.append(ProjectOut(
            id=p.id, name=p.name, description=p.description or "",
            created_at=p.created_at.isoformat(),
            run_count=db.query(Run).filter(Run.project_id == p.id).count(),
        ))
    return out


@router.post("", response_model=ProjectOut, status_code=201)
def create_project(payload: ProjectCreate, db: Session = Depends(get_db)):
    project = Project(name=payload.name.strip(), description=payload.description.strip())
    if not project.name:
        raise HTTPException(400, "Project name cannot be empty.")
    db.add(project)
    db.commit()
    db.refresh(project)
    config.project_dir(project.id).mkdir(parents=True, exist_ok=True)
    return ProjectOut(
        id=project.id, name=project.name, description=project.description or "",
        created_at=project.created_at.isoformat(), run_count=0,
    )


@router.post("/import", response_model=RunOut, status_code=201)
async def import_completed_run(archive: UploadFile = File(...), db: Session = Depends(get_db)):
    filename = archive.filename or "imported_run.zip"
    if not filename.lower().endswith(".zip"):
        raise HTTPException(400, "Please upload a .zip archive.")

    max_bytes = config.MAX_IMPORT_ZIP_MB * 1024 * 1024
    tmp_dir = config.DATA_DIR / "_imports"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    tmp_path = tmp_dir / f"upload_{__import__('uuid').uuid4().hex}.zip"
    try:
        try:
            await save_upload(archive, tmp_path, max_bytes)
        except UploadLimitError as exc:
            raise HTTPException(413, str(exc)) from exc

        project_name = Path(filename).stem.strip() or "Imported project"
        project = Project(name=project_name, description="Imported completed extraction run")
        db.add(project)
        db.commit()
        db.refresh(project)

        run = Run(
            project_id=project.id,
            name=project_name,
            status="completed",
            model_name=config.DEFAULT_MODEL_NAME,
            base_url=config.DEFAULT_BASE_URL,
            schema_json=json.dumps({"schema_name": project_name, "model_name": config.DEFAULT_MODEL_NAME, "version": "1.0", "fields": []}),
        )
        db.add(run)
        db.commit()
        db.refresh(run)

        try:
            imported = await asyncio.to_thread(import_archive_contents, tmp_path, config.run_dir(project.id, run.id))
        except ImportArchiveError as exc:
            db.delete(run)
            db.delete(project)
            db.commit()
            shutil.rmtree(config.project_dir(project.id), ignore_errors=True)
            raise HTTPException(422, str(exc))
        except Exception as exc:
            db.delete(run)
            db.delete(project)
            db.commit()
            shutil.rmtree(config.project_dir(project.id), ignore_errors=True)
            raise HTTPException(500, f"Could not import the completed run: {exc}")

        imported_model = str(imported["schema"].get("model") or imported["schema"].get("model_name") or config.DEFAULT_MODEL_NAME)
        run.model_name = imported_model
        imported["schema"]["model_name"] = imported_model
        run.schema_json = json.dumps(imported["schema"], ensure_ascii=False, indent=2)
        run.started_at = run.created_at
        run.finished_at = run.created_at
        db.add(run)

        for position, item in enumerate(imported["documents"]):
            pdf_path = config.document_pdf_path(project.id, run.id, item["slug"])
            status = "done" if item["completed"] else "failed"
            error = "" if status == "done" else item["completion_error"]
            doc = Document(
                run_id=run.id,
                position=position,
                original_filename=item["original_filename"],
                slug=item["slug"],
                status=status,
                current_stage="done" if status == "done" else "agents",
                stage_error=error,
                file_size_bytes=pdf_path.stat().st_size if pdf_path.exists() else None,
            )
            db.add(doc)

        failed_count = sum(not item["completed"] for item in imported["documents"])
        run.status = "failed" if failed_count == len(imported["documents"]) else "completed_with_errors" if failed_count else "completed"

        db.commit()
        db.refresh(run)
        return _run_to_out(run)
    finally:
        tmp_path.unlink(missing_ok=True)


@router.get("/{project_id}", response_model=ProjectOut)
def get_project(project_id: str, db: Session = Depends(get_db)):
    project = db.get(Project, project_id)
    if not project:
        raise HTTPException(404, "Project not found.")
    return ProjectOut(
        id=project.id, name=project.name, description=project.description or "",
        created_at=project.created_at.isoformat(),
        run_count=db.query(Run).filter(Run.project_id == project.id).count(),
    )


@router.delete("/{project_id}", status_code=204)
def delete_project(project_id: str, db: Session = Depends(get_db)):
    project = db.get(Project, project_id)
    if not project:
        raise HTTPException(404, "Project not found.")
    active_statuses = {"created", "running"}
    if any(
        run.status in active_statuses
        or any(d.status in {"queued", "ingesting", "rag_indexing", "extracting"} for d in run.documents)
        for run in project.runs
    ):
        raise HTTPException(409, "Cannot delete a project while one of its runs is still processing. Wait until processing finishes or fails.")
    db.delete(project)
    db.commit()
    shutil.rmtree(config.project_dir(project_id), ignore_errors=True)
    return None
