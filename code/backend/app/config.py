"""
Central configuration for the backend service.
"""

import os
import re
from pathlib import Path

REPO_ROOT = Path(os.environ.get("REPO_ROOT", Path(__file__).resolve().parents[2]))

DATA_DIR = Path(os.environ.get("DATA_DIR", "/data"))
PROJECTS_DIR = DATA_DIR / "projects"
DB_PATH = DATA_DIR / "app.db"

DATABASE_URL = os.environ.get("DATABASE_URL", f"sqlite:///{DB_PATH}")

DEFAULT_MODEL_NAME = os.environ.get("OLLAMA_MODEL", "qwen2.5:14b")

# Local/open-weight Ollama models suitable for schema-driven extraction.
# Keep the qwen2.5:14b model first and as the default.
OLLAMA_MODEL_OPTIONS = [
    {"name": "qwen2.5:14b", "label": "Qwen 2.5 14B (default)", "description": "Current default; balanced local extraction model."},
    {"name": "qwen3:30b", "label": "Qwen 3 30B", "description": "Strong reasoning and agent capabilities; 30.5B MoE."},
    {"name": "gpt-oss:20b", "label": "GPT-OSS 20B", "description": "Open-weight reasoning and agentic model; 20B."},
    {"name": "mistral-small3.2:24b", "label": "Mistral Small 3.2 24B", "description": "Strong instruction following and structured/function-calling behaviour."},
    {"name": "gemma3:27b", "label": "Gemma 3 27B", "description": "Multimodal-capable open model with long context."},
]
OLLAMA_MODEL_NAMES = {item["name"] for item in OLLAMA_MODEL_OPTIONS}

def is_supported_ollama_model(name: str) -> bool:
    return str(name or "").strip() in OLLAMA_MODEL_NAMES
DEFAULT_BASE_URL = os.environ.get("OLLAMA_BASE_URL", "http://ollama:11434")
PDF_COLLECTION_DIR = os.environ.get("PDF_COLLECTION_DIR", "documents").strip("/ ") or "documents"


def resolve_ollama_base_url(value: str | None) -> str:
    resolved = (value or DEFAULT_BASE_URL).strip().rstrip("/")
    legacy = {
        "http://thesis_ollama:11434",
        "http://localhost:11434",
        "http://127.0.0.1:11434",
    }
    if resolved in legacy:
        return DEFAULT_BASE_URL.rstrip("/")
    return resolved

_step_timeout = os.environ.get("PIPELINE_STEP_TIMEOUT_SECONDS", "")
STEP_TIMEOUT_SECONDS = int(_step_timeout) if _step_timeout.strip() else None

MAX_UPLOAD_MB = int(os.environ.get("MAX_UPLOAD_MB", "80"))
MAX_UPLOAD_TOTAL_MB = int(os.environ.get("MAX_UPLOAD_TOTAL_MB", "512"))
MAX_IMPORT_ZIP_MB = int(os.environ.get("MAX_IMPORT_ZIP_MB", "500"))
MAX_IMPORT_UNPACK_MB = int(os.environ.get("MAX_IMPORT_UNPACK_MB", "2048"))
WORKER_LEASE_SECONDS = max(60, int(os.environ.get("WORKER_LEASE_SECONDS", "180")))

CORS_ORIGINS = [
    origin.strip()
    for origin in os.environ.get("CORS_ORIGINS", "*").split(",")
    if origin.strip()
]


def ensure_dirs() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    PROJECTS_DIR.mkdir(parents=True, exist_ok=True)


_SLUG_UNSAFE = re.compile(r"[^a-zA-Z0-9_-]+")


def slugify_filename(original_filename: str) -> str:
    stem = Path(original_filename).stem
    slug = _SLUG_UNSAFE.sub("_", stem).strip("_")
    return slug or "document"


def project_dir(project_id: str) -> Path:
    return PROJECTS_DIR / project_id


def run_dir(project_id: str, run_id: str) -> Path:
    return project_dir(project_id) / "runs" / run_id


def run_schema_path(project_id: str, run_id: str) -> Path:
    return run_dir(project_id, run_id) / "extract.json"


def run_pdfs_dir(project_id: str, run_id: str) -> Path:
    return run_dir(project_id, run_id) / "pdfs"


def run_collection_dir(project_id: str, run_id: str) -> Path:
    root = run_pdfs_dir(project_id, run_id)
    configured = root / PDF_COLLECTION_DIR
    if configured.is_dir() or not root.is_dir():
        return configured

    # Reuse an existing run's collection without depending on its old name or moving user data when the installation's default changes.
    candidates = []
    for folder in [root, *sorted(path for path in root.iterdir() if path.is_dir() and not path.name.startswith("."))]:
        if any(path.is_file() and path.suffix.lower() == ".pdf" for path in folder.iterdir()):
            candidates.append(folder)
    return candidates[0] if len(candidates) == 1 else configured


def run_ingestion_dir(project_id: str, run_id: str) -> Path:

    # Backwards-compatible alias: ingestion artefacts now live beside the PDF,
    # exactly as they do in the terminal workflow.
    return run_collection_dir(project_id, run_id)


def run_agents_dir(project_id: str, run_id: str) -> Path:

    # Site outputs intentionally use the same name as the CLI output root.
    return run_dir(project_id, run_id) / "outputs"


def run_logs_dir(project_id: str, run_id: str) -> Path:
    return run_dir(project_id, run_id) / "logs"


def document_pdf_path(project_id: str, run_id: str, slug: str) -> Path:
    return run_collection_dir(project_id, run_id) / f"{slug}.pdf"


def document_paper_dir(project_id: str, run_id: str, slug: str) -> Path:
    return run_collection_dir(project_id, run_id) / slug


def document_agents_out_dir(project_id: str, run_id: str, slug: str) -> Path:
    return run_agents_dir(project_id, run_id) / slug


def document_log_path(project_id: str, run_id: str, slug: str, stage: str) -> Path:
    d = run_logs_dir(project_id, run_id)
    d.mkdir(parents=True, exist_ok=True)
    return d / f"{slug}.{stage}.log"
