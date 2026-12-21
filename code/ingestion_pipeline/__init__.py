"""
Ingestion pipeline
"""
try:
    import pymupdf.layout   # noqa: F401
except ImportError:
    print("Error: pymupdf.layout not found")
    pass

from .run_ingestion_pipeline import run_pipeline

__all__ = [
    "run_pipeline"
]

