from __future__ import annotations

import datetime
import json
import logging
import queue
import shutil
import subprocess
import sys
import threading
import time
import contextlib
import fcntl
import os
import signal
import uuid
from sqlalchemy import or_
from pathlib import Path
from typing import Optional


from . import config
from .db import new_session
from .models import Document, Run, now as utcnow
from .runtime_contract import read_tail, extraction_completion, ACTIVE_DOCUMENT_STATES

logger = logging.getLogger("orchestrator")
logger.setLevel(logging.INFO)
if not logger.handlers:
    _h = logging.StreamHandler(sys.stdout)
    _h.setFormatter(logging.Formatter("[%(asctime)s] %(levelname)s orchestrator: %(message)s"))
    logger.addHandler(_h)




@contextlib.contextmanager
def _document_lock(agents_out_dir: Path):
    """
    Shared document lock used by retry cleanup and extraction aggregates.
    """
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

class PipelineStageError(RuntimeError):
    def __init__(self, stage: str, message: str):
        super().__init__(message)
        self.stage = stage


def _terminate_process_group(proc) -> None:
    if proc.poll() is not None:
        return
    try:
        os.killpg(proc.pid, signal.SIGTERM)
        proc.wait(timeout=5)
    except (ProcessLookupError, subprocess.TimeoutExpired):
        if proc.poll() is None:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()


def _run_subprocess(cmd: list, log_path: Path, cwd: Path, stop_event=None) -> dict:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    full_env = {**os.environ, "PYTHONPATH": str(cwd), "PYTHONUNBUFFERED": "1"}
    stage_timer = time.perf_counter()
    with open(log_path, "w", encoding="utf-8") as log_fh:
        log_fh.write(f"$ {' '.join(cmd)}\n\n"); log_fh.flush()
        proc = subprocess.Popen(cmd, cwd=str(cwd), env=full_env, stdout=log_fh,
                                stderr=subprocess.STDOUT, start_new_session=True)
        try:
            while proc.poll() is None:
                if stop_event is not None and stop_event.is_set():
                    raise PipelineStageError("interrupted", "Processing interrupted by service shutdown; checkpoints preserved.")
                if config.STEP_TIMEOUT_SECONDS and time.perf_counter() - stage_timer > config.STEP_TIMEOUT_SECONDS:
                    raise PipelineStageError("timeout", f"Step timed out after {config.STEP_TIMEOUT_SECONDS}s")
                try: proc.wait(timeout=1)
                except subprocess.TimeoutExpired: pass
        finally:
            _terminate_process_group(proc)
    elapsed = round(time.perf_counter() - stage_timer, 3)
    if proc.returncode != 0:
        raise PipelineStageError("subprocess", f"Exited with code {proc.returncode}.\n\n--- log tail ---\n{read_tail(log_path, 4000)}")
    return {"seconds": elapsed, "status": "completed"}


def _update_timing_file(path: Path, key: str, value: dict) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            payload = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        except Exception:
            payload = {}
        payload[key] = value
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp.replace(path)
    except Exception:
        logger.exception("Could not update timing file %s", path)


def _tail_file(path: Path, max_chars: int) -> str:
    return read_tail(path, max_chars)


def _set_status(db, document: Document, *, status: Optional[str] = None, stage: Optional[str] = None, error: Optional[str] = None) -> None:
    if status is not None:
        document.status = status
    if stage is not None:
        document.current_stage = stage
    if error is not None:
        document.stage_error = error
    document.updated_at = utcnow()
    db.add(document)
    db.commit()


def _capture_human_retry_state(agents_out: Path) -> dict:
    """
    Capture only human-verified field checkpoints before a retry cleanup.
    """
    snapshot = {"fields": [], "override_history": []}
    fields_root = agents_out / "fields"
    if fields_root.is_dir():
        for field_dir in sorted(fields_root.iterdir()):
            if not field_dir.is_dir():
                continue
            field_final = field_dir / "field_final.json"
            override_path = field_dir / "human_override.json"
            try:
                field_data = json.loads(field_final.read_text(encoding="utf-8"))
            except Exception:
                field_data = None
            # If an interruption happened after the durable human override was written but before field_final.json, recover from the embedded post-override snapshot.
            if not isinstance(field_data, dict):
                try:
                    override_data = json.loads(override_path.read_text(encoding="utf-8"))
                except Exception:
                    override_data = None
                field_data = (override_data or {}).get("field_snapshot") if isinstance(override_data, dict) else None
            if not isinstance(field_data, dict) or field_data.get("human_verified") is not True:
                continue
            files = {}
            for name in ("field_final.json", "human_override.json", "task_4_quality.json"):
                path = field_dir / name
                if path.exists():
                    try:
                        files[name] = path.read_text(encoding="utf-8")
                    except Exception:
                        pass
            if "field_final.json" not in files:
                files["field_final.json"] = json.dumps(field_data, indent=2, ensure_ascii=False)
            snapshot["fields"].append({"relative_dir": str(field_dir.relative_to(agents_out)), "files": files})

    final_path = agents_out / "final_response.json"
    try:
        final_data = json.loads(final_path.read_text(encoding="utf-8"))
        history = (final_data.get("metadata") or {}).get("human_overrides") or []
        if isinstance(history, list):
            snapshot["override_history"] = history
    except Exception:
        pass
    return snapshot


def _restore_human_retry_state(agents_out: Path, snapshot: dict) -> None:
    """
    Restore previously captured human checkpoints after retry cleanup.
    """
    if not isinstance(snapshot, dict):
        return
    for item in snapshot.get("fields") or []:
        if not isinstance(item, dict):
            continue
        relative_dir = item.get("relative_dir")
        if not relative_dir:
            continue
        field_dir = agents_out / relative_dir
        field_dir.mkdir(parents=True, exist_ok=True)
        for name, content in (item.get("files") or {}).items():
            path = field_dir / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content, encoding="utf-8")
    history = snapshot.get("override_history")
    if history:
        agents_out.mkdir(parents=True, exist_ok=True)
        (agents_out / "human_override_history.json").write_text(
            json.dumps(history, indent=2, ensure_ascii=False), encoding="utf-8"
        )


def process_document(project_id: str, run_id: str, document_id: str, stop_event=None) -> None:
    db = new_session()
    try:
        run = db.get(Run, run_id)
        document = db.get(Document, document_id)
        if run is None or document is None:
            return
        document.attempts = (document.attempts or 0) + 1
        document_timings = {}
        document_timer = time.perf_counter()
        _set_status(db, document, status="ingesting", stage="ingestion", error="")

        pdf_path = config.document_pdf_path(project_id, run.id, document.slug)
        ingestion_out = config.run_ingestion_dir(project_id, run.id)
        paper_dir = config.document_paper_dir(project_id, run.id, document.slug)
        agents_out = config.document_agents_out_dir(project_id, run.id, document.slug)
        timing_path = agents_out / "timings.json"

        # Retry/resume retains automatic checkpoints and human decisions.
        # The extraction pipeline checks its input/configuration fingerprint before reusing any automated field. It replaces incomplete results.
        agents_out.mkdir(parents=True, exist_ok=True)

        # The ingestion runner owns the external publication lock, identity check, staging and rollback. Never move its live generation from the API.

        # --- 1. Ingestion pipeline (one PDF) --------------------------------
        log_path = config.document_log_path(project_id, run.id, document.slug, "01_ingestion")
        cmd = [
            sys.executable, "-m", "ingestion_pipeline.run_ingestion_pipeline",
            str(pdf_path), "-o", str(ingestion_out),
            "--timings-output", str(timing_path),
        ]
        _stage_timer = time.perf_counter()
        try:
            document_timings["ingestion"] = _run_subprocess(cmd, log_path, cwd=config.REPO_ROOT, stop_event=stop_event)
            _update_timing_file(timing_path, "orchestrator_ingestion", document_timings["ingestion"])
        except PipelineStageError as e:
            document_timings["ingestion"] = {"seconds": round(time.perf_counter() - _stage_timer, 3), "status": "failed"}
            _update_timing_file(timing_path, "orchestrator_ingestion", document_timings["ingestion"])
            _set_status(db, document, status="queued" if e.stage == "interrupted" else "failed", stage="ingestion", error=str(e))
            return

        if not (paper_dir / "manifest.json").exists():
            _set_status(db, document, status="failed", stage="ingestion",
                        error="Ingestion finished but produced no manifest.json (see log).")
            return

        _try_record_page_count(db, document, paper_dir)

        # --- 2. RAG indexing --------------------------------------------------
        _set_status(db, document, status="rag_indexing", stage="rag")
        log_path = config.document_log_path(project_id, run.id, document.slug, "02_rag")
        cmd = [
            sys.executable, "-m", "rag_pipeline.run_rag_pipeline",
            "--paper-dir", str(paper_dir),
            "--timings-output", str(timing_path),
        ]
        _stage_timer = time.perf_counter()
        try:
            document_timings["rag"] = _run_subprocess(cmd, log_path, cwd=config.REPO_ROOT, stop_event=stop_event)
            _update_timing_file(timing_path, "orchestrator_rag", document_timings["rag"])
        except PipelineStageError as e:
            document_timings["rag"] = {"seconds": round(time.perf_counter() - _stage_timer, 3), "status": "failed"}
            _update_timing_file(timing_path, "orchestrator_rag", document_timings["rag"])
            _set_status(db, document, status="queued" if e.stage == "interrupted" else "failed", stage="rag", error=str(e))
            return

        if not (paper_dir / "chroma_store").exists():
            _set_status(db, document, status="failed", stage="rag",
                        error="RAG step finished but no chroma_store directory was produced "
                                f"at {paper_dir / 'chroma_store'} (see log).")
            return

        # --- 3. Agents (extraction) --------------------------------------------
        _set_status(db, document, status="extracting", stage="agents")
        log_path = config.document_log_path(project_id, run.id, document.slug, "03_agents")
        schema_path = config.run_schema_path(project_id, run.id)
        cmd = [
            sys.executable, "-m", "agents.crew_pipeline",
            "--paper-dir", str(paper_dir),
            "--schema", str(schema_path),
            "--output-dir", str(agents_out),
            "--model", str(run.model_name or config.DEFAULT_MODEL_NAME),
            "--base-url", config.resolve_ollama_base_url(run.base_url),
            "--timings-output", str(timing_path),
        ]
        _stage_timer = time.perf_counter()
        try:
            document_timings["agents"] = _run_subprocess(cmd, log_path, cwd=config.REPO_ROOT, stop_event=stop_event)
            _update_timing_file(timing_path, "orchestrator_agents", document_timings["agents"])
        except PipelineStageError as e:
            document_timings["agents"] = {"seconds": round(time.perf_counter() - _stage_timer, 3), "status": "failed"}
            _update_timing_file(timing_path, "orchestrator_agents", document_timings["agents"])
            _set_status(db, document, status="queued" if e.stage == "interrupted" else "failed", stage="agents", error=str(e))
            return

        if not (agents_out / "final_response.json").exists():
            _set_status(db, document, status="failed", stage="agents",
                        error="Extraction finished but produced no final_response.json (see log).")
            return
        if not (agents_out / "extraction.json").exists():
            _set_status(db, document, status="failed", stage="agents",
                        error="Extraction finished but produced no extraction.json (see log).")
            return

        try:
            import json as _json
            final_payload = _json.loads((agents_out / "final_response.json").read_text(encoding="utf-8"))
            schema_payload = json.loads(schema_path.read_text(encoding="utf-8"))
            complete, error = extraction_completion(final_payload, [field["field_name"] for field in schema_payload["fields"]])
            if not complete:
                _set_status(db, document, status="failed", stage="agents", error=error[:8000])
                return

        except Exception as exc:
            _set_status(db, document, status="failed", stage="agents",
                        error=f"Could not validate extraction completion state: {exc}")
            return

        document_timings["total"] = {"seconds": round(time.perf_counter() - document_timer, 3), "status": "completed"}
        document_timings["unit"] = "seconds"
        document_timings["measurement"] = "wall_clock_time"
        _update_timing_file(timing_path, "orchestrator", document_timings)
        try:
            payload = json.loads(timing_path.read_text(encoding="utf-8")) if timing_path.exists() else {}
            payload["total_pipeline"] = {
                "seconds": document_timings["total"]["seconds"],
                "status": "completed",
                "measurement": "wall_clock_time",
                "unit": "seconds",
            }
            tmp = timing_path.with_name(timing_path.name + ".tmp")
            tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
            tmp.replace(timing_path)
        except Exception:
            logger.exception("Could not finalize timing file for document %s", document.id)
        _set_status(db, document, status="done", stage="done", error="")
        logger.info("Document %s completed successfully.", document.id)

    except Exception as exc:  # pragma: no cover - defensive catch-all
        logger.exception("Unexpected failure processing document %s", document_id)
        try:
            _set_status(db, document, status="failed", stage=document.current_stage or "unknown",
                        error=f"Unexpected error: {exc}")
        except Exception:
            pass
    finally:
        db.close()


def _try_record_page_count(db, document: Document, paper_dir: Path) -> None:
    import json
    manifest_path = paper_dir / "manifest.json"
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        pc = manifest.get("document", {}).get("page_count")
        if pc:
            document.page_count = int(pc)
            db.add(document)
            db.commit()
    except Exception:
        pass


def _finalize_run_status(run_id: str) -> None:
    db = new_session()
    try:
        run = db.get(Run, run_id)
        if not run:
            return
        docs = db.query(Document).filter(Document.run_id == run_id).all()
        if any(d.status in ("queued", "ingesting", "rag_indexing", "extracting") for d in docs):
            return
        failed = [d for d in docs if d.status == "failed"]
        if not docs:
            run.status = "completed"
        elif failed and len(failed) == len(docs):
            run.status = "failed"
        elif failed:
            run.status = "completed_with_errors"
        else:
            run.status = "completed"
        run.finished_at = utcnow()
        db.add(run)
        db.commit()
    finally:
        db.close()


class Orchestrator:
    def __init__(self) -> None:
        self._queue = queue.Queue()
        self._thread = None
        self._lock = threading.Lock()
        self._pending = set()
        self._stop_event = threading.Event()
        self.owner = uuid.uuid4().hex

    def start(self) -> None:
        with self._lock:
            if self._thread and self._thread.is_alive():
                return
            self._stop_event.clear()
            self._thread = threading.Thread(target=self._worker_loop, daemon=True, name="pipeline-worker")
            self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        self._queue.put(None)
        if self._thread:
            self._thread.join(timeout=15)

    def enqueue(self, project_id: str, run_id: str, document_id: str) -> None:
        with self._lock:
            if document_id in self._pending:
                return
            self._pending.add(document_id)
        self._queue.put((project_id, run_id, document_id))

    def recover_incomplete(self) -> None:
        db = new_session()
        try:
            now = utcnow()
            stuck = db.query(Document).filter(Document.status.in_(ACTIVE_DOCUMENT_STATES),
                or_(Document.processing_owner.is_(None), Document.lease_until.is_(None), Document.lease_until < now)).all()
            for doc in stuck:
                doc.status = "queued"; doc.current_stage = "queued"
                doc.processing_owner = None; doc.lease_until = None
            db.commit()
            for doc in stuck:
                run = db.get(Run, doc.run_id)
                if run: self.enqueue(run.project_id, run.id, doc.id)
        finally:
            db.close()

    def _claim(self, document_id: str) -> bool:
        db = new_session()
        try:
            now = utcnow()
            claimed = db.query(Document).filter(Document.id == document_id, Document.status == "queued",
                or_(Document.processing_owner.is_(None), Document.lease_until < now)).update({
                    Document.processing_owner: self.owner,
                    Document.lease_until: now + datetime.timedelta(seconds=config.WORKER_LEASE_SECONDS),
                    Document.status: "ingesting", Document.current_stage: "ingestion"}, synchronize_session=False)
            db.commit()
            return claimed == 1
        finally:
            db.close()

    def _heartbeat(self, document_id: str, stopped: threading.Event) -> None:
        while not stopped.wait(max(10, config.WORKER_LEASE_SECONDS // 3)):
            db = new_session()
            try:
                db.query(Document).filter(Document.id == document_id, Document.processing_owner == self.owner).update({
                    Document.lease_until: utcnow() + datetime.timedelta(seconds=config.WORKER_LEASE_SECONDS)}, synchronize_session=False)
                db.commit()
            except Exception:
                logger.exception("Could not renew document lease %s", document_id)
            finally: db.close()

    def _release(self, document_id: str) -> None:
        db = new_session()
        try:
            db.query(Document).filter(Document.id == document_id, Document.processing_owner == self.owner).update({
                Document.processing_owner: None, Document.lease_until: None}, synchronize_session=False)
            db.commit()
        finally: db.close()

    def _worker_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                item = self._queue.get(timeout=5)
            except queue.Empty:
                try: self.recover_incomplete()
                except Exception: logger.exception("Could not recover queued documents")
                continue
            if item is None:
                self._queue.task_done()
                if self._stop_event.is_set():
                    break
                continue  # Ignore a shutdown wake-up left by a previous start.
            project_id, run_id, document_id = item
            heartbeat_stop = threading.Event()
            heartbeat = None
            process_lock = None
            try:
                # A file lock supplements the database lease for local shared data:
                # a transient heartbeat failure must not permit duplicate execution.
                lock_root = config.run_agents_dir(project_id, run_id) / ".locks"
                lock_root.mkdir(parents=True, exist_ok=True)
                process_lock = (lock_root / f"{document_id}.process.lock").open("a+")
                try: fcntl.flock(process_lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError: continue
                if not self._claim(document_id): continue
                heartbeat = threading.Thread(target=self._heartbeat, args=(document_id, heartbeat_stop), daemon=True)
                heartbeat.start()
                db = new_session()
                try:
                    run = db.get(Run, run_id)
                    if run is None: continue
                    if run.status in {"created", "queued"}:
                        run.status = "running"; run.finished_at = None
                        run.started_at = run.started_at or utcnow(); db.commit()
                finally: db.close()
                process_document(project_id, run_id, document_id, stop_event=self._stop_event)
            except Exception:
                logger.exception("Worker loop error for document %s", document_id)
            finally:
                heartbeat_stop.set()
                if heartbeat: heartbeat.join(timeout=5)
                try: self._release(document_id)
                except Exception: logger.exception("Could not release document lease %s", document_id)
                if process_lock:
                    process_lock.close()
                try: _finalize_run_status(run_id)
                except Exception: logger.exception("Could not finalize run %s", run_id)
                with self._lock: self._pending.discard(document_id)
                self._queue.task_done()


orchestrator = Orchestrator()
