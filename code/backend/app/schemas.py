from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
from agents.models import ExtractionSchema, ExtractionField, FieldConstraint


FieldConstraintIn = FieldConstraint


class ExtractFieldIn(ExtractionField):
    field_name: str
    description: str
    normalisation_rules: str = ""
    validation_constraints: FieldConstraintIn = Field(default_factory=FieldConstraintIn)
    priority_level: Literal["critical", "standard", "optional"] = "standard"
    evidence_preference: Literal["auto", "narrative", "structured", "balanced"] = "auto"
    depends_on: List[str] = Field(default_factory=list)

    @field_validator("field_name")
    @classmethod
    def _slug_like(cls, v: str) -> str:
        v = v.strip()
        if not v:
            raise ValueError("field_name cannot be empty")
        return v


class ExtractSchemaIn(ExtractionSchema):
    schema_name: str
    model: Optional[str] = None
    model_name: str = "qwen2.5:14b"
    version: str = "1.0"
    description: str = ""
    fields: List[ExtractFieldIn]

    @model_validator(mode="after")
    def _shared_extraction_contract(self):
        ExtractionSchema.model_validate(self.model_dump())
        return self

    @field_validator("fields")
    @classmethod
    def _at_least_one(cls, v):
        if not v:
            raise ValueError("The extraction schema needs at least one field.")
        names = [f.field_name for f in v]
        if len(names) != len(set(names)):
            raise ValueError("Field names must be unique.")
        return v


class HumanOverrideIn(BaseModel):
    final_value: Any = None
    rationale: str = ""
    evidence_excerpt: Optional[str] = None
    location: Optional[Dict[str, Any]] = None
    verified_absence: bool = False


class ProjectCreate(BaseModel):
    name: str
    description: str = ""


class ProjectOut(BaseModel):
    id: str
    name: str
    description: str
    created_at: str
    run_count: int = 0

    model_config = ConfigDict(from_attributes=True)


class DocumentOut(BaseModel):
    id: str
    original_filename: str
    slug: str
    status: str
    current_stage: str
    stage_error: str
    page_count: Optional[int] = None
    position: int

    model_config = ConfigDict(from_attributes=True)


class RunOut(BaseModel):
    id: str
    project_id: str
    name: str
    status: str
    model_name: str
    base_url: str
    created_at: str
    started_at: Optional[str] = None
    finished_at: Optional[str] = None
    extract_schema: Dict[str, Any] = Field(alias="schema")
    documents: List[DocumentOut] = Field(default_factory=list)

    model_config = ConfigDict(from_attributes=True, populate_by_name=True)


class RunSummaryOut(BaseModel):
    id: str
    project_id: str
    name: str
    status: str
    created_at: str
    document_count: int
    done_count: int
    failed_count: int

    model_config = ConfigDict(from_attributes=True)
