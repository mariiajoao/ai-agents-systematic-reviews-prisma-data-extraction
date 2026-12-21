"""
Pydantic models for schema-driven extraction and JSON task outputs.
"""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, ConfigDict, Field, model_validator, field_validator
import math
import re


PriorityLevel = Literal["critical", "standard", "optional"]
EvidencePreference = Literal["auto", "narrative", "structured", "balanced"]

# "inferred" marks a value that RAG could not ground
FieldStatus = Literal["found", "not_found", "ambiguous", "low_relevance", "not_reported", "failed", "inferred"]

SelectedSource = Literal["synthesis", "A", "B", "VLM", "HUMAN", "fallback_A", "fallback_B", "fallback_tie", "tie", "none"]

# Provenance of how a field's evidence was obtained:
#   "rag"           -- normal path: top RAG-retrieved candidates.
#   "full_document" -- fallback path: RAG found nothing usable, so the whole
ExtractionMode = Literal["rag", "structured_table", "full_document", "deep_scan", "vlm"]


class FieldConstraint(BaseModel):
    model_config = ConfigDict(extra="forbid")
    type: str = Field(default="string")
    required: bool = Field(default=True)
    minimum: Optional[float] = None
    maximum: Optional[float] = None
    min_length: Optional[int] = Field(default=None, ge=0)
    max_length: Optional[int] = Field(default=None, ge=0)
    pattern: Optional[str] = None
    enum: Optional[List[Any]] = None
    items: Optional[FieldConstraint] = None
    properties: Optional[Dict[str, FieldConstraint]] = None

    @field_validator("type")
    @classmethod
    def canonical_type(cls, value):
        aliases = {"str": "string", "text": "string", "int": "integer",
                   "float": "number", "double": "number", "numeric": "number",
                   "bool": "boolean", "list": "array", "dict": "object",
                   "mapping": "object", "json": "object"}
        value = aliases.get(value.strip().lower(), value.strip().lower())
        if value not in {"string", "integer", "number", "boolean", "array", "object"}:
            raise ValueError("Unsupported constraint type")
        return value

    @model_validator(mode="after")
    def consistent_constraints(self):
        for bound in (self.minimum, self.maximum):
            if bound is not None and not math.isfinite(bound):
                raise ValueError("Constraint bounds must be finite")
        if self.minimum is not None and self.maximum is not None and self.minimum > self.maximum:
            raise ValueError("minimum must not exceed maximum")
        if self.min_length is not None and self.max_length is not None and self.min_length > self.max_length:
            raise ValueError("min_length must not exceed max_length")
        if self.pattern is not None:
            if self.type != "string":
                raise ValueError("pattern requires a string type")
            try:
                re.compile(self.pattern)
            except re.error as exc:
                raise ValueError("Invalid constraint pattern") from exc
        if (self.minimum is not None or self.maximum is not None) and self.type not in {"number", "integer"}:
            raise ValueError("Numeric bounds require a numeric type")
        if (self.min_length is not None or self.max_length is not None) and self.type not in {"string", "array", "object"}:
            raise ValueError("Length bounds require a string or collection")
        if self.items is not None and self.type != "array":
            raise ValueError("items requires an array type")
        if self.properties is not None and self.type != "object":
            raise ValueError("properties requires an object type")
        if self.enum is not None and not self.enum:
            raise ValueError("enum must contain at least one value")
        if self.enum is not None:
            from .value_constraints import coerce_value, INVALID
            contract = self.model_dump(mode="json", exclude_none=True)
            contract.pop("enum", None)
            if any(coerce_value(value, contract) is INVALID or (value is None and self.required) for value in self.enum):
                raise ValueError("Every enum member must satisfy the type and constraints")
        return self


class ExtractionField(BaseModel):
    model_config = ConfigDict(extra="forbid")
    field_name: str = Field(min_length=1)
    description: str = Field(min_length=1)
    normalisation_rules: str = ""
    validation_constraints: FieldConstraint = Field(default_factory=FieldConstraint)
    priority_level: PriorityLevel = "standard"
    evidence_preference: EvidencePreference = "auto"
    depends_on: List[str] = Field(default_factory=list)

    @field_validator("field_name", "description")
    @classmethod
    def nonempty_contract_text(cls, value):
        if not value.strip():
            raise ValueError("Field name and description cannot be blank")
        return value.strip()


class ExtractionSchema(BaseModel):
    model_config = ConfigDict(extra="forbid")
    schema_name: str
    model: Optional[str] = None
    model_name: str = "qwen2.5:14b"
    version: str
    description: str
    fields: List[ExtractionField]

    @model_validator(mode="after")
    def valid_field_graph(self):
        if not self.fields:
            raise ValueError("An extraction schema must contain fields")
        names = [f.field_name for f in self.fields]
        if len(set(names)) != len(names):
            raise ValueError("Field names must be unique")
        graph = {f.field_name: f.depends_on for f in self.fields}
        visited, active = set(), set()
        def visit(name):
            if name not in graph:
                raise ValueError(f"Unknown dependency: {name}")
            if name in active:
                raise ValueError("Cyclic field dependencies")
            if name in visited:
                return
            active.add(name)
            for dependency in graph[name]:
                visit(dependency)
            active.remove(name)
            visited.add(name)
        for name in names:
            visit(name)
        return self


class SourceLocation(BaseModel):
    page: Optional[int] = Field(default=None, ge=1)
    section: Optional[str] = None
    source_file: Optional[str] = None
    chunk_index: Optional[int] = None
    table_id: Optional[str] = None
    table_row: Optional[str] = None
    table_column: Optional[str] = None
    fig_id: Optional[str] = None
    content_type: Optional[str] = None


class CandidateEvidence(BaseModel):
    rank: int
    field_name: str
    value: Optional[Any] = None

    # The complete stored source passage for this candidate.
    verbatim: str

    # Short direct span, when one was identified, that supports candidate.value.
    evidence_excerpt: Optional[str] = None
    location: SourceLocation
    score: float
    semantic_score: Optional[float] = None
    lexical_score: Optional[float] = None
    rrf_score: Optional[float] = None
    retrieval_score: Optional[float] = None
    query_coverage: Optional[float] = None

    # Retrieval provenance flags.
    # These are diagnostics only.
    lexical_reserve: bool = False
    lexical_reserve_query_index: Optional[int] = None
    retrieval_origin: Optional[str] = None
    confidence: Optional[float] = None
    reasoning: str
    source_id: Optional[str] = None
    original_candidate_rank: Optional[int] = None
    source_flags: Dict[str, Any] = Field(default_factory=dict)


class AnswerValidation(BaseModel):
    """
    Semantic checks are explicit; absent checks remain unknown.
    """
    model_config = ConfigDict(extra="forbid", strict=True)
    field_fit: Optional[bool] = None
    scope_fit: Optional[bool] = None
    value_supported: Optional[bool] = None
    coverage_complete: Optional[bool] = None
    unresolved_conflict: bool = False
    issues: List[str] = Field(default_factory=list)
    components: List[Dict[str, Any]] = Field(default_factory=list)
    assessment_target: Dict[str, str] = Field(default_factory=dict)


class CandidateDiscovery(BaseModel):
    """
    LLM-discovered hypothesis from one retrieved evidence candidate.
    """
    rank: int
    candidate_value: Optional[Any] = None
    verbatim: Optional[str] = None
    evidence_excerpt: Optional[str] = None
    location: Optional[SourceLocation] = None
    reasoning: str = ""


class CandidateAssessment(BaseModel):
    """
    LLM assessment of one retrieved evidence candidate.
    """
    rank: int
    relevant: bool
    candidate_value: Optional[Any] = None
    verbatim: Optional[str] = None
    evidence_excerpt: Optional[str] = None
    location: Optional[SourceLocation] = None
    reasoning: str = ""
    confidence: Optional[float] = None
    section_title: Optional[str] = None
    section_group: Optional[str] = None
    section_prior: Optional[float] = None
    target_document_specificity: Optional[float] = None
    other_work_likelihood: Optional[float] = None


class FieldExtractionResult(BaseModel):
    field_name: str
    final_value: Optional[Any]
    evidence_excerpt: Optional[str] = None
    verbatim: Optional[str] = None
    location: Optional[SourceLocation] = None
    reasoning: str = ""
    status: FieldStatus = "not_found"
    confidence: Optional[float] = 0.0

    # Independent estimate of how complete the extracted answer is
    # with respect to the information explicitly requested by the schema field.
    completeness_confidence: Optional[float] = None
    needs_human_review: bool = True
    human_verified: bool = False

    # Diagnostics explaining why the fallback gate did or did not trigger.
    fallback_decision: Dict[str, Any] = Field(default_factory=dict)
    top_candidates: List[CandidateEvidence] = Field(default_factory=list)
    candidate_discoveries: List[CandidateDiscovery] = Field(default_factory=list)
    candidate_assessments: List[CandidateAssessment] = Field(default_factory=list)
    supporting_candidate_ranks: List[int] = Field(default_factory=list)
    extraction_mode: ExtractionMode = "rag"
    retrieval_diagnostics: Dict[str, Any] = Field(default_factory=dict)
    confidence_breakdown: Dict[str, float] = Field(default_factory=dict)
    answer_validation: Dict[str, Any] = Field(default_factory=dict)


class Task1PlanField(BaseModel):
    field_name: str
    description: str
    normalisation_rules: str = ""
    validation_constraints: FieldConstraint = Field(default_factory=FieldConstraint)
    priority_level: PriorityLevel = "standard"
    evidence_preference: EvidencePreference = "auto"
    depends_on: List[str] = Field(default_factory=list)
    extraction_strategy: str = "use_schema_description_and_evidence_only"
    review_policy: str = "flag low-confidence or missing evidence for human review"


class ExtractionPlanOutput(BaseModel):
    agent_id: str = "orchestrator"
    schema_name: str
    schema_version: str
    paper_id: Optional[str] = None
    description: str = ""
    fields: List[Task1PlanField]


class AgentExtractionOutput(BaseModel):
    agent_id: str
    schema_name: str
    schema_version: str
    model: str
    temperature: float
    fields: List[FieldExtractionResult]


class DeepScanDecision(BaseModel):
    field_name: str
    status: Literal["found", "not_found", "rejected", "ambiguous"]
    final_value: Any
    verbatim_excerpt: Optional[str]
    reasoning: str = Field(min_length=1)
    confidence: Optional[float] = Field(ge=0, le=1)
    completeness_confidence: Optional[float] = Field(ge=0, le=1)

    @model_validator(mode="after")
    def consistent_answer(self):
        if self.status == "found":
            if self.final_value is None or not self.verbatim_excerpt or self.confidence is None or self.completeness_confidence is None:
                raise ValueError("Found scan answers require a value, quote and confidence scores")
        elif self.final_value is not None:
            raise ValueError("Unresolved scan answers must have a null value")
        if self.status == "not_found" and (self.verbatim_excerpt is not None or self.confidence is not None or self.completeness_confidence is not None):
            raise ValueError("Absent slice answers must use explicit null evidence and scores")
        return self


class AdjudicationFieldOutput(BaseModel):
    field_name: str
    status: FieldStatus = "not_found"
    selected_source: SelectedSource
    selected_candidate_rank: Optional[int] = None
    final_value: Optional[Any]
    evidence_excerpt: Optional[str] = None
    verbatim: Optional[str] = None
    location: Optional[SourceLocation] = None
    confidence: Optional[float]
    needs_human_review: bool
    review_reasons: List[str] = Field(default_factory=list)
    answer_validation: Dict[str, Any] = Field(default_factory=dict)
    human_verified: bool = False
    completeness_confidence: Optional[float] = None
    fallback_decision: Dict[str, Any] = Field(default_factory=dict)
    has_relevant_alternative: bool = False
    rationale: str
    selection_reasoning: str = ""
    chosen_evidence: Optional[CandidateEvidence] = None
    supporting_candidate_ranks: List[int] = Field(default_factory=list)
    supporting_evidence: List[CandidateEvidence] = Field(default_factory=list)
    alternatives: Dict[str, Any] = Field(default_factory=dict)
    confidence_breakdown: Dict[str, float] = Field(default_factory=dict)

    # Explicitly preserve human-review provenance when a field is reloaded from a checkpoint and materialised again into aggregate outputs.
    absence_proof: Dict[str, Any] = Field(default_factory=dict)
    validation_mode: Optional[str] = None
    human_override: Optional[Dict[str, Any]] = None
    human_context_contract: Optional[str] = None
    review_policy: Dict[str, float] = Field(default_factory=dict)
    decision_history: List[Dict[str, Any]] = Field(default_factory=list)
    provenance_complete: bool = False


class AdjudicationOutput(BaseModel):
    adjudicator_id: str
    schema_name: str
    schema_version: str
    fields: List[AdjudicationFieldOutput]


class QAFieldCheck(BaseModel):
    field_name: str
    passed: bool
    issues: List[str] = Field(default_factory=list)
    corrected_needs_human_review: bool


class QAOutput(BaseModel):
    reviewer_id: str
    overall_passed: bool
    checks: List[QAFieldCheck]


class FinalResponse(BaseModel):
    schema_name: str
    schema_version: str
    extraction_version: str
    final_fields: List[AdjudicationFieldOutput]
    quality_gate: QAOutput

    # Field-level execution failures are exposed explicitly at the top level
    # so downstream orchestration does not have to infer them from metadata.
    completed_fields: List[str] = Field(default_factory=list)
    failed_fields: List[Dict[str, str]] = Field(default_factory=list)
    execution_status: str = "completed"
    quality_status: str = "passed"
    metadata: Dict[str, Any] = Field(default_factory=dict)
