"""
Tool to load the ingestion artifacts and extraction schema.
"""

from __future__ import annotations

import json

from pathlib import Path
from typing import Any, Dict

from crewai.tools import BaseTool
from pydantic import BaseModel, Field


class LoadArtifactsInput(BaseModel):
    paper_dir: str = Field(description = "Path to ingestion output folder with manifest.json")
    schema_path: str = Field(description = "Path to extraction schema JSON file")
    max_section_preview: int = Field(
        default = 12,
        ge = 0,
        le = 50,
        description = "Maximum number of section entries to include in the preview",
    )


class LoadIngestionArtifactsTool(BaseTool):
    name: str = "load_ingestion_artifacts"
    description: str = (
        "Loads manifest/metadata/sections and extraction schema for a paper. "
        "Returns a compact JSON summary for downstream extraction tasks."
    )
    args_schema: type[BaseModel] = LoadArtifactsInput

    def _run(self, paper_dir: str, schema_path: str, max_section_preview: int = 12) -> Dict[str, Any]:
        paper = Path(paper_dir)
        schema_file = Path(schema_path)

        manifest_path = paper / "manifest.json"
        metadata_path = paper / "metadata.json"
        sections_path = paper / "sections.json"
        text_path = paper / "text.txt"
        tables_path = paper / "tables" / "index.json"
        figures_path = paper / "figures" / "index.json"

        if not manifest_path.exists():
            raise FileNotFoundError(
                f"manifest.json not found in '{paper}'. Run ingestion first."
            )
        if not schema_file.exists():
            raise FileNotFoundError(f"schema file not found: '{schema_file}'")

        with open(manifest_path, "r", encoding="utf-8") as fh:
            manifest = json.load(fh)

        metadata = {}
        if metadata_path.exists():
            with open(metadata_path, "r", encoding="utf-8") as fh:
                metadata = json.load(fh)

        sections = []
        if sections_path.exists():
            with open(sections_path, "r", encoding="utf-8") as fh:
                sections = json.load(fh)

        with open(schema_file, "r", encoding="utf-8") as fh:
            schema = json.load(fh)

        tables = []
        if tables_path.exists():
            with open(tables_path, "r", encoding="utf-8") as fh:
                tables = json.load(fh)

        figures = []
        if figures_path.exists():
            with open(figures_path, "r", encoding="utf-8") as fh:
                figures = json.load(fh)

        document = manifest.get("document", {}) if isinstance(manifest, dict) else {}
        pipeline = manifest.get("pipeline", {}) if isinstance(manifest, dict) else {}
        status = manifest.get("status", {}) if isinstance(manifest, dict) else {}
        artifacts = manifest.get("artifacts", {}) if isinstance(manifest, dict) else {}
        section_preview = sections[:max_section_preview] if isinstance(sections, list) else []

        return {
            "paper_id": paper.name,
            "paper_dir": str(paper),
            "schema": schema,
            "manifest": manifest,
            "metadata": metadata,
            "document": document,
            "pipeline": pipeline,
            "status": status,
            "artifacts": artifacts,
            "sections_preview": section_preview,
            "artifacts_presence": {
                "text_txt": text_path.exists(),
                "tables_index": tables_path.exists(),
                "figures_index": figures_path.exists(),
            },
            "artifact_counts": {
                "sections": len(sections) if isinstance(sections, list) else 0,
                "tables": len(tables) if isinstance(tables, list) else 0,
                "figures": len(figures) if isinstance(figures, list) else 0,
            },
            "source_paths": {
                "manifest": str(manifest_path),
                "metadata": str(metadata_path) if metadata_path.exists() else None,
                "sections": str(sections_path) if sections_path.exists() else None,
                "text": str(text_path) if text_path.exists() else None,
                "tables_index": str(tables_path) if tables_path.exists() else None,
                "figures_index": str(figures_path) if figures_path.exists() else None,
            },
        }
