import json

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import FileResponse, PlainTextResponse
from sqlalchemy.orm import Session

from .. import config
from ..db import get_db
from ..models import Run, Document
from .. import results as results_mod
from ..schemas import HumanOverrideIn
from ..runtime_contract import read_tail, extraction_completion
from ..orchestrator import _finalize_run_status
from agents.contracts import human_context_fingerprint

router = APIRouter(prefix="/api/runs/{run_id}/documents", tags=["documents"])


def _get_run_and_doc(run_id: str, document_id: str, db: Session) -> tuple[Run, Document]:
    run = db.get(Run, run_id)
    if not run:
        raise HTTPException(404, "Run not found.")
    document = db.get(Document, document_id)
    if not document or document.run_id != run_id:
        raise HTTPException(404, "Document not found.")
    return run, document


@router.get("/{document_id}/pdf")
def get_pdf(run_id: str, document_id: str, db: Session = Depends(get_db)):
    run, document = _get_run_and_doc(run_id, document_id, db)
    path = config.document_pdf_path(run.project_id, run_id, document.slug)
    if not path.exists():
        raise HTTPException(404, "PDF file not found on disk.")
    return FileResponse(
        path, media_type="application/pdf",
        filename=document.original_filename,
        content_disposition_type="inline",
    )


@router.get("/{document_id}/extraction")
def get_extraction(run_id: str, document_id: str, db: Session = Depends(get_db)):
    """
    Return the compact, schema-ordered extraction for one document.
    """
    run, document = _get_run_and_doc(run_id, document_id, db)
    path = config.document_agents_out_dir(run.project_id, run_id, document.slug) / "extraction.json"
    if not path.exists():
        raise HTTPException(404, "Extraction JSON not found. The agents stage may not have completed yet.")
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise HTTPException(500, f"Could not read extraction.json: {exc}")


@router.get("/{document_id}/extraction/file")
def get_extraction_file(run_id: str, document_id: str, db: Session = Depends(get_db)):
    """
    Download the compact extraction JSON for one document.
    """
    run, document = _get_run_and_doc(run_id, document_id, db)
    path = config.document_agents_out_dir(run.project_id, run_id, document.slug) / "extraction.json"
    if not path.exists():
        raise HTTPException(404, "Extraction JSON not found. The agents stage may not have completed yet.")
    return FileResponse(path, media_type="application/json", filename=f"{document.slug}_extraction.json")


@router.get("/{document_id}/field/{field_name}")
def get_field_detail(run_id: str, document_id: str, field_name: str, db: Session = Depends(get_db)):
    run, document = _get_run_and_doc(run_id, document_id, db)
    detail = results_mod.load_field_detail(run.project_id, run_id, document.slug, field_name)
    detail["document"] = {"id": document.id, "original_filename": document.original_filename}
    return detail


@router.post("/{document_id}/field/{field_name}/override")
def human_override(run_id: str, document_id: str, field_name: str, payload: HumanOverrideIn, db: Session = Depends(get_db)):
    """
    Apply and persist a human correction while retaining the automated trace.
    """
    run, document = _get_run_and_doc(run_id, document_id, db)
    agents_out = config.document_agents_out_dir(run.project_id, run_id, document.slug)
    schema = json.loads(run.schema_json)
    field_def = next((f for f in schema.get("fields", []) if f.get("field_name") == field_name), None)
    if field_def is None:
        raise HTTPException(404, f"Field not found in extraction schema: {field_name}")
    try:
        context_contract = human_context_fingerprint(field_def, config.document_pdf_path(run.project_id, run_id, document.slug), schema_context={"schema_name": schema.get("schema_name"), "schema_version": schema.get("version"), "description": schema.get("description", "")})
        updated = results_mod.apply_human_override(agents_out, field_name, payload.model_dump(), field_def=field_def, context_contract=context_contract)
    except FileNotFoundError as exc:
        raise HTTPException(404, str(exc))
    except ValueError as exc:
        raise HTTPException(400, str(exc))
    final_path = agents_out / "final_response.json"
    if document.status == "failed" and final_path.exists():
        complete, _ = extraction_completion(json.loads(final_path.read_text(encoding="utf-8")), [field["field_name"] for field in schema["fields"]])
        if complete:
            document.status = "done"
            document.current_stage = "done"
            document.stage_error = ""
            db.add(document); db.commit()
            _finalize_run_status(run_id)
    return {"field": updated, "message": "Human override saved."}


@router.get("/{document_id}/progress")
def get_progress(run_id: str, document_id: str, db: Session = Depends(get_db)):
    run, document = _get_run_and_doc(run_id, document_id, db)
    schema = json.loads(run.schema_json)
    progress = results_mod.run_progress(schema["fields"], run.project_id, run_id, document.slug)
    return {
        "document": {
            "id": document.id, "status": document.status,
            "current_stage": document.current_stage, "stage_error": document.stage_error,
        },
        **progress,
    }


@router.get("/{document_id}/log/{stage}", response_class=PlainTextResponse)
def get_log(run_id: str, document_id: str, stage: str, db: Session = Depends(get_db)):
    run, document = _get_run_and_doc(run_id, document_id, db)
    stage_map = {
        "ingestion": "01_ingestion", "rag": "02_rag", "agents": "03_agents",
    }
    suffix = stage_map.get(stage)
    if not suffix:
        raise HTTPException(404, "Unknown stage. Use one of: ingestion, rag, agents.")
    path = config.document_log_path(run.project_id, run_id, document.slug, suffix)
    if not path.exists():
        return "(no log yet)"
    return read_tail(path)
