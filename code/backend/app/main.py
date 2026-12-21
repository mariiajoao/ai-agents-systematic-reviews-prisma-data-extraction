import logging

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from . import config
from .db import Base, engine, run_lightweight_migrations
from .orchestrator import orchestrator
from .routers import runs
from .routers import documents
from .routers import projects

logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(levelname)s %(name)s: %(message)s")

app = FastAPI(
    title="Extraction Studio API",
    description="Backend orchestrating the ingestion / RAG / agentic extraction pipeline over uploaded PDFs.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=config.CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(projects.router)
app.include_router(runs.router)
app.include_router(documents.router)


@app.on_event("startup")
def on_startup():
    config.ensure_dirs()
    Base.metadata.create_all(bind=engine)
    run_lightweight_migrations()
    orchestrator.start()
    orchestrator.recover_incomplete()


@app.on_event("shutdown")
def on_shutdown():
    orchestrator.stop()


@app.get("/api/config")
def app_config():
    return {
        "ollama_base_url": config.DEFAULT_BASE_URL,
        "default_model": config.DEFAULT_MODEL_NAME,
        "ollama_models": config.OLLAMA_MODEL_OPTIONS,
    }


@app.get("/api/health")
def health():
    return {
        "status": "ok" if orchestrator._thread and orchestrator._thread.is_alive() else "worker_unavailable",
        "ollama_base_url": config.DEFAULT_BASE_URL,
        "ollama_model": config.DEFAULT_MODEL_NAME,
    }
