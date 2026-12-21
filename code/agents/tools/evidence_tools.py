"""Deterministic evidence processing between retrieval and LLM extraction.

The extraction schema is the only source of field-specific information.  This
module deliberately contains no knowledge of concrete extraction fields.
"""
from __future__ import annotations

import re
import math
from typing import Any, Dict, List

from crewai.tools import BaseTool
from pydantic import BaseModel, Field


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        if value is None or isinstance(value, bool):
            return default
        result = float(value)
        return result if math.isfinite(result) else default
    except (TypeError, ValueError, OverflowError):
        return default

_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from",
    "has", "have", "in", "is", "it", "its", "of", "on", "or", "such",
    "that", "the", "their", "this", "to", "used", "using", "was", "were",
    "which", "with", "any", "each", "how", "what", "when", "where", "will",
    "specific", "discussed", "field", "information",
    "application", "applications", "details", "value", "name", "supported",
}
_WORD_RE = re.compile(r"[a-z0-9]+")


def _keywords(text: str) -> set:
    return {
        w for w in _WORD_RE.findall((text or "").lower())
        if len(w) > 2 and w not in _STOPWORDS
    }

def _topicality(field_description: str, candidate_text: str, context: str = "") -> float:
    field_kw = _keywords(field_description)
    if not field_kw:
        return 0.0
    candidate_kw = _keywords(candidate_text)
    overlap = len(field_kw & candidate_kw) / len(field_kw)
    # Longer description terms are usually more discriminative than generic
    # words such as generic terms. Require at least one of
    # the strongest terms when the description contains enough detail.
    anchors = sorted(field_kw, key=lambda w: (-len(w), w))[:3]
    anchor_hits = sum(1 for a in anchors if a in candidate_kw)
    # Rich descriptions need more than one matching concept before a chunk is
    # considered genuinely on-topic. This prevents a generic occurrence of a
    # single word from becoming the answer to a much more specific field.
    required_anchors = 2 if len(field_kw) >= 5 else 1
    anchor_hit = anchor_hits >= required_anchors
    context_kw = _keywords(context)
    context_hit = bool(context_kw & candidate_kw) if context_kw else True
    score = 0.70 * overlap + 0.20 * (1.0 if anchor_hit else 0.0) + 0.10 * (1.0 if context_hit else 0.0)
    return max(0.0, min(1.0, score))


def _source_profile(field_description: str, validation_type: str = "string", evidence_preference: str = "auto", agent_focus: str = "auto") -> str:
    """
    Resolve the source preference from generic schema metadata only.
    """
    preference = (evidence_preference or "auto").strip().lower()
    if preference in {"narrative", "structured", "balanced"}:
        return preference

    validation = (validation_type or "string").strip().lower()
    if validation in {"number", "integer", "float", "decimal", "numeric", "boolean"}:
        return "structured"

    if agent_focus == "narrative":
        return "narrative"
    # Auto mode keeps both narrative and structured evidence viable.
    return "balanced"


def _section_quality(candidate: Dict[str, Any]) -> float:
    """
    Return a soft, document-structure prior for evidence selection.
    """
    loc = candidate.get("location") or {}
    section = str(
        loc.get("section")
        or candidate.get("section_title")
        or ""
    ).strip().lower()
    group = str(candidate.get("section_group") or "").strip().lower()

    score = 0.60
    if group in {"primary", "methods", "method", "results", "data", "analysis"}:
        score += 0.20
    elif group in {"reference", "references", "bibliography", "background"}:
        score -= 0.15

    # Generic structural cues. These do not assert that one section is always
    # correct; they simply help break ties between otherwise similar passages.
    positive = (
        "methods", "method", "materials", "participants", "study design",
        "results", "result", "data", "analysis", "statistical", "experimental",
        "procedure", "implementation", "characteristics",
    )
    negative = (
        "references", "bibliography", "acknowledg", "author contributions",
        "conflict of interest", "competing interests",
    )
    if any(term in section for term in positive):
        score += 0.12
    if any(term in section for term in negative):
        score -= 0.18

    return max(0.0, min(1.0, score))


def _content_specificity(candidate: Dict[str, Any], profile: str = "narrative") -> float:
    loc = candidate.get("location") or {}
    content_type = str(
        loc.get("content_type") or candidate.get("content_type") or ""
    ).lower()
    if profile == "structured":
        return {"tabular": 1.0, "narrative": 0.88}.get(content_type, 0.72)
    if profile == "balanced":
        return {"narrative": 0.92, "tabular": 0.92}.get(content_type, 0.75)
    return {"narrative": 1.0, "tabular": 0.72}.get(content_type, 0.75)


class BuildFieldQueriesInput(BaseModel):
    field_name: str
    field_description: str
    normalisation_rules: str = ""
    validation_type: str = "string"
    resolved_context: str = ""


class BuildFieldQueriesTool(BaseTool):
    name: str = "build_field_queries"
    description: str = "Build diverse semantic queries for a schema field."
    args_schema: type[BaseModel] = BuildFieldQueriesInput

    def _run(self, field_name: str, field_description: str, normalisation_rules: str = "", validation_type: str = "string", resolved_context: str = "") -> Dict[str, Any]:
        readable = field_name.replace("_", " ").strip()
        description = field_description.strip()
        context = resolved_context.strip()
        queries: List[str] = []

        # The deterministic backup planner is deliberately schema-driven.
        tokens = [
            t for t in re.findall(r"[A-Za-z0-9][A-Za-z0-9_-]*", description.lower())
            if len(t) > 2 and t not in _STOPWORDS
        ]
        # Preserve informative multi-word fragments from the description.
        anchors: List[str] = []
        for n in (3, 2):
            for i in range(max(0, len(tokens) - n + 1)):
                phrase = " ".join(tokens[i:i+n])
                if phrase not in anchors:
                    anchors.append(phrase)
                if len(anchors) >= 5:
                    break
            if len(anchors) >= 5:
                break

        bases = [
            readable,
            f"{readable} participants",
            f"{readable} population",
            f"{readable} results",
        ]

        metadata_terms = {
            "publication", "published", "publication year", "title", "author",
            "authorship", "journal", "venue", "doi", "identifier", "date",
            "bibliographic", "bibliography",
        }
        desc_lower = description.lower()
        if any(term in desc_lower for term in metadata_terms):
            bases.extend([f"{readable} first page", f"{readable} header", f"{readable} bibliographic"])
        bases.extend(anchors[:3])
        if validation_type and validation_type.lower() not in {"string", "str"}:
            bases.append(f"{readable} {validation_type}")
        if context:
            context_terms = [
                t for t in re.findall(r"[A-Za-z0-9][A-Za-z0-9_-]*", context.lower())
                if len(t) > 3 and t not in _STOPWORDS
            ]
            if context_terms:
                bases.append(f"{' '.join(context_terms[:6])} {readable}")

        seen = set()
        for query in bases:
            query = " ".join(str(query).split()).strip()
            key = query.lower()
            if query and key not in seen:
                seen.add(key)
                queries.append(query)

        return {"field_name": field_name, "resolved_context": context, "queries": queries[:20]}


class SelectTopCandidatesInput(BaseModel):
    field_name: str
    rag_results: List[Dict[str, Any]]
    field_description: str = ""
    validation_type: str = "string"
    evidence_preference: str = "auto"
    max_candidates: int = Field(default=10, ge=1, le=18)
    agent_focus: str = "auto"
    resolved_context: str = ""


class SelectTopCandidatesTool(BaseTool):
    name: str = "select_top_candidates"
    description: str = (
        "Deduplicate and diversify RAG evidence while preserving semantic and RRF scores. "
        "The candidate budget remains fixed; source preference comes from generic schema metadata."
    )
    args_schema: type[BaseModel] = SelectTopCandidatesInput

    def _run(self, field_name: str, rag_results: List[Dict[str, Any]], field_description: str = "", validation_type: str = "string", evidence_preference: str = "auto", max_candidates: int = 3, agent_focus: str = "auto", resolved_context: str = "") -> Dict[str, Any]:
        if not rag_results:
            return {"field_name": field_name, "top_candidates": []}

        profile = _source_profile(
            field_description=field_description,
            validation_type=validation_type,
            evidence_preference=evidence_preference,
            agent_focus=agent_focus,
        )

        def base_score(item: Dict[str, Any]) -> float:
            # Hybrid retriever exposes "score" as the final ranking signal.
            return _safe_float(item.get("rerank_score", item.get("score", item.get("semantic_score", item.get("rrf_score", 0.0)))))

        def adjusted_score(item: Dict[str, Any]) -> float:
            content_type = str((item.get("location") or {}).get("content_type") or item.get("content_type") or "").lower()
            text = str(item.get("text") or "")
            topical = _topicality(field_description, text, resolved_context)
            lexical = _safe_float(item.get("lexical_score", 0.0))
            source_bonus = {
                "structured": {"tabular": 0.025, "narrative": 0.0},
                "narrative": {"narrative": 0.012, "tabular": 0.008},
                "balanced": {"narrative": 0.0, "tabular": 0.0},
            }[profile]
            # A small exact-label signal helps when the paper uses the field
            # wording literally.
            label = re.sub(r"[_-]+", " ", field_name.lower()).strip()
            label_bonus = 0.04 if label and label in text.lower() else 0.0
            # Section suitability is a soft structural prior.
            section_quality = _section_quality(item)
            section_bonus = 0.08 * (section_quality - 0.60)
            return 0.50 * base_score(item) + 0.24 * lexical + 0.21 * topical + source_bonus.get(content_type, 0.0) + label_bonus + section_bonus

        ordered = sorted(rag_results, key=adjusted_score, reverse=True)
        seen = set()
        pool: List[Dict[str, Any]] = []
        for item in ordered:
            content_type = str((item.get("location") or {}).get("content_type") or item.get("content_type") or "").lower()
            if content_type == "figure_caption":
                continue
            text = (item.get("text") or "").strip()
            if not text:
                continue
            key = re.sub(r"\s+", " ", text).lower()
            if key in seen:
                continue
            seen.add(key)
            pool.append(item)

        # Keep a broad evidence pool. A candidate is allowed through if either
        # semantic/lexical retrieval or generic topicality says it is useful.
        relevant_pool = [
            item for item in pool
            if _safe_float(item.get("lexical_score", 0.0)) >= 0.08
            or _topicality(field_description, item.get("text", ""), resolved_context) >= 0.10
            or _safe_float(item.get("score", 0.0)) >= 0.45
            or str((item.get("location") or {}).get("section") or "").strip().lower() == "document_header"
        ] or pool

        by_type = {
            "narrative": [x for x in relevant_pool if str((x.get("location") or {}).get("content_type") or x.get("content_type") or "").lower() == "narrative"],
            "tabular": [x for x in relevant_pool if str((x.get("location") or {}).get("content_type") or x.get("content_type") or "").lower() == "tabular"],
        }

        chosen = list(relevant_pool[:max_candidates])
        header_items = [
            x for x in relevant_pool
            if str((x.get("location") or {}).get("section") or "").strip().lower() == "document_header"
        ]
        if header_items and header_items[0] not in chosen and max_candidates > 0:
            if len(chosen) >= max_candidates:
                chosen[-1] = header_items[0]
            else:
                chosen.append(header_items[0])

        if len(chosen) < max_candidates:
            for ctype in ("narrative", "tabular"):
                for item in by_type[ctype]:
                    if item not in chosen:
                        chosen.append(item)
                        if len(chosen) >= max_candidates:
                            break
                if len(chosen) >= max_candidates:
                    break

        candidates = []
        for rank, item in enumerate(chosen[:max_candidates], start=1):
            meta = item.get("metadata") or {}
            location = item.get("location") or {
                "page": meta.get("page"),
                "section": meta.get("section"),
                "source_file": meta.get("source_file"),
                "chunk_index": meta.get("chunk_index", meta.get("sub_chunk")),
                "table_id": meta.get("table_id"),
                "table_row": meta.get("table_row"),
                "table_column": meta.get("table_column"),
                "fig_id": meta.get("fig_id"),
                "content_type": meta.get("content_type"),
            }
            candidates.append({
                "rank": rank,
                "field_name": field_name,
                "value": None,
                "verbatim": str(item.get("text") or "").strip(),
                "location": location,
                "score": round(_safe_float(item.get("score", 0.0)), 4),
                "semantic_score": round(_safe_float(item.get("semantic_score", item.get("score", 0.0))), 4),
                "lexical_score": round(_safe_float(item.get("lexical_score", 0.0)), 4),
                "rrf_score": (round(_safe_float(item["rrf_score"]), 6) if item.get("rrf_score") is not None else None),
                "retrieval_score": round(_safe_float(item.get("retrieval_score", item.get("score", 0.0))), 4),
                "query_coverage": round(_safe_float(item.get("query_coverage", 0.0)), 4),
                "relevance_confidence": round(_topicality(field_description, item.get("text", ""), resolved_context), 4),
                "extraction_confidence": None,
                "rerank_score": round(_safe_float(item.get("rerank_score", item.get("score", 0.0))), 4),
                "lexical_reserve": bool(item.get("lexical_reserve", False)),
                "lexical_reserve_query_index": item.get("lexical_reserve_query_index"),
                "retrieval_origin": item.get("retrieval_origin", "rag"),
                "evidence_window": item.get("evidence_window", []),
                "table_context": item.get("table_context"),
                "reasoning": (
                    f"Rerank score={_safe_float(item.get('rerank_score', item.get('score', 0.0))):.3f}; "
                    f"lexical={_safe_float(item.get('lexical_score', 0.0)):.3f}; "
                    f"topicality={_topicality(field_description, item.get('text', ''), resolved_context):.3f}; "
                    f"source={location.get('content_type') or 'unknown'}."
                ),
            })

        return {
            "field_name": field_name,
            "source_preference": profile,
            "top_candidates": candidates,
            "candidate_source_counts": {
                "narrative": sum(1 for c in candidates if (c.get("location") or {}).get("content_type") == "narrative"),
                "tabular": sum(1 for c in candidates if (c.get("location") or {}).get("content_type") == "tabular"),
            },
        }


class ComputeConfidenceInput(BaseModel):
    top_candidates: List[Dict[str, Any]]
    priority_level: str = "standard"
    field_name: str = ""
    field_description: str = ""
    validation_type: str = "string"
    evidence_preference: str = "auto"
    resolved_context: str = ""


class ComputeConfidenceTool(BaseTool):
    name: str = "compute_confidence"
    description: str = "Compute conservative retrieval confidence from hybrid relevance, topicality, specificity and ambiguity."
    args_schema: type[BaseModel] = ComputeConfidenceInput

    def _run(
        self,
        top_candidates: List[Dict[str, Any]],
        priority_level: str = "standard",
        field_name: str = "",
        field_description: str = "",
        validation_type: str = "string",
        evidence_preference: str = "auto",
        resolved_context: str = "",
    ) -> Dict[str, Any]:
        if not top_candidates:
            return {"confidence": 0.0, "status": "not_found"}

        profile = _source_profile(field_description, validation_type, evidence_preference)
        best = top_candidates[0]
        score = _safe_float(best.get("score", best.get("semantic_score", 0.0)))
        lexical = _safe_float(best.get("lexical_score", 0.0))
        topical = _safe_float(best.get("relevance_confidence", _topicality(field_description, best.get("verbatim", ""), resolved_context)))
        specificity = _content_specificity(best, profile)
        content_type = str((best.get("location") or {}).get("content_type") or "").lower()
        if content_type == "tabular":
            specificity = max(specificity, 0.95)

        confidence = 0.48 * score + 0.22 * lexical + 0.18 * topical + 0.12 * specificity

        # A retrieval score alone must never create high extraction confidence.
        # If the field has only weak lexical/topical evidence, explicitly mark it
        # unresolved so the full-document fallback can take over.
        if topical < 0.12 and lexical < 0.10:
            return {"confidence": round(min(confidence, 0.35), 4), "status": "low_relevance"}

        status = "found"
        if len(top_candidates) > 1:
            second = _safe_float(top_candidates[1].get("score", top_candidates[1].get("semantic_score", 0.0)))
            if abs(score - second) < 0.025 and lexical < 0.25:
                status = "ambiguous"
                confidence = min(confidence, 0.68)

        return {"confidence": round(max(0.0, min(0.92, confidence)), 4), "status": status}


class BuildHumanReviewInput(BaseModel):
    confidence: float
    priority_level: str = "standard"


class BuildHumanReviewDecisionTool(BaseTool):
    name: str = "build_human_review_decision"
    description: str = "Decide whether deterministic confidence requires human review."
    args_schema: type[BaseModel] = BuildHumanReviewInput
    _THRESHOLDS = {"critical": 0.80, "standard": 0.70, "optional": 0.55}

    def _run(self, confidence: float, priority_level: str = "standard") -> Dict[str, Any]:
        threshold = self._THRESHOLDS.get(priority_level, self._THRESHOLDS["standard"])
        return {
            "needs_human_review": bool(confidence < threshold),
            "threshold_used": threshold,
        }
