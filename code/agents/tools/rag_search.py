"""
Tool to run evidence-grounded retrieval on top of rag_pipeline.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, List, Optional
from functools import lru_cache

from crewai.tools import BaseTool
from pydantic import BaseModel, Field

from rag_pipeline.config import CHROMA_CONFIG, EMBEDDING_CONFIG, RETRIEVAL_CONFIG
from rag_pipeline.rag.retriever import Retriever
from rag_pipeline.contracts import index_cache_identity
import json


@lru_cache(maxsize=8)
def _retriever_for_contract(paper_dir: str, mode: str, identity: str, config_json: str) -> Retriever:
    """
    Reuse the per-paper Retriever during one run to avoid repeated Chroma/embedding setup.
    """
    config = json.loads(config_json)
    return Retriever(
        paper_output_dir=Path(paper_dir),
        embedding_config=config["embedding"],
        chroma_config=config["chroma"],
        retrieval_config=config["retrieval"],
        cache_config=None,
    )


def _cached_retriever(paper_dir: str, mode: str = "hybrid") -> Retriever:
    retrieval = {**RETRIEVAL_CONFIG, "mode": mode}
    identity = index_cache_identity(Path(paper_dir), EMBEDDING_CONFIG, retrieval, CHROMA_CONFIG)
    config = json.dumps({"embedding": EMBEDDING_CONFIG, "retrieval": retrieval, "chroma": CHROMA_CONFIG}, sort_keys=True)
    return _retriever_for_contract(paper_dir, mode, identity, config)


_cached_retriever.cache_clear = _retriever_for_contract.cache_clear


class RAGSearchInput(BaseModel):
    paper_dir: str = Field(description="Path to indexed paper directory")
    queries: List[str] = Field(description="List of semantic search queries")
    top_k: int = Field(default=7, ge=1, le=30)
    content_type: Optional[str] = Field(
        default=None, description="Optional filter: narrative/tabular/figure_caption"
    )


class RAGSearchTool(BaseTool):
    name: str = "rag_search"
    description: str = (
        "Runs RAG retrieval for one or multiple queries and returns scored chunks with "
        "location metadata (page, section, source_file, chunk_index)."
    )
    args_schema: type[BaseModel] = RAGSearchInput

    def _run(
        self,
        paper_dir: str,
        queries: List[str],
        top_k: int = 7,
        content_type: Optional[str] = None,
    ) -> Dict[str, Any]:
        if not queries:
            return {"results": []}

        retriever = _cached_retriever(str(Path(paper_dir).resolve()), os.environ.get("EXTRACTION_RETRIEVAL_MODE", "hybrid"))

        cleaned_queries = [q.strip() for q in queries if q and q.strip()]
        if not cleaned_queries:
            return {"results": []}

        if len(cleaned_queries) == 1:
            results = retriever.retrieve(
                query=cleaned_queries[0],
                top_k=top_k,
                content_type=content_type,
            )
        else:
            results = retriever.retrieve_multi(
                queries=cleaned_queries,
                top_k=top_k,
                content_type=content_type,
            )

        normalised = []
        for item in results:
            meta = item.get("metadata", {})
            normalised.append(
                {
                    "text": item.get("text", ""),
                    "score": item.get("score", 0.0),
                    "semantic_score": item.get("semantic_score", item.get("score", 0.0)),
                    "lexical_score": item.get("lexical_score", 0.0),
                    "retrieval_score": item.get("retrieval_score", item.get("score", 0.0)),
                    "lexical_reserve_query_index": item.get("lexical_reserve_query_index"),
                    "retrieval_origin": item.get("retrieval_origin", "rag"),
                    "retrieval_mode": item.get("retrieval_mode", retriever.mode),
                    "rrf_score": item.get("rrf_score", None),
                    "rerank_score": item.get("rerank_score", item.get("score", 0.0)),
                    "query_coverage": item.get("query_coverage", 0.0),
                    "lexical_reserve": bool(item.get("lexical_reserve", False)),
                    "evidence_window": item.get("evidence_window", []),
                    "location": {
                        "page": meta.get("page"),
                        "section": meta.get("section"),
                        "source_file": meta.get("source_file"),
                        "chunk_index": item.get("chunk_index")
                        if item.get("chunk_index") is not None
                        else meta.get("chunk_index", meta.get("sub_chunk", meta.get("figure_number"))),
                        "table_id": meta.get("table_id"),
                        "table_row": meta.get("table_row"),
                        "table_column": meta.get("table_column"),
                        "fig_id": meta.get("fig_id"),
                        "content_type": meta.get("content_type"),
                    },
                    "metadata": meta,
                }
            )

        return {
            "queries": cleaned_queries,
            "results": normalised,
            "count": len(normalised),
            "requested_top_k": top_k,
        }


class FullDocumentChunksInput(BaseModel):
    paper_dir: str = Field(description="Path to indexed paper directory")


class FullDocumentChunksTool(BaseTool):
    name: str = "full_document_chunks"
    description: str = (
        "Returns EVERY indexed chunk for a paper (narrative + tabular + figure-caption), "
        "in document order, with no similarity search involved. Used as a last-resort "
        "fallback tier: when a field can't be grounded via RAG (even with a wide net), "
        "this lets the pipeline walk the entire document in small groups instead of "
        "giving up, since the answer might exist but never surface via semantic search "
        "(e.g. it uses different wording than every query tried, or the embedding model "
        "just missed it)."
    )
    args_schema: type[BaseModel] = FullDocumentChunksInput

    def _run(self, paper_dir: str) -> Dict[str, Any]:
        retriever = _cached_retriever(str(Path(paper_dir).resolve()), os.environ.get("EXTRACTION_RETRIEVAL_MODE", "hybrid"))
        chunks = retriever.get_all_chunks()
        normalised = []
        for chunk in chunks:
            meta = chunk.get("metadata", {})
            normalised.append(
                {
                    "text": chunk.get("text", ""),
                    "location": {
                        "page": meta.get("page"),
                        "section": meta.get("section"),
                        "source_file": meta.get("source_file"),
                        # get_all_chunks() returns raw {id, text, metadata}
                        # (no similarity search happened), so chunk-order/type
                        # info lives in "metadata", not at the top level.
                        "chunk_index": meta.get(
                            "chunk_index", meta.get("sub_chunk", meta.get("figure_number"))
                        ),
                        "table_id": meta.get("table_id"),
                        "table_row": meta.get("table_row"),
                        "table_column": meta.get("table_column"),
                        "fig_id": meta.get("fig_id"),
                        "content_type": meta.get("content_type"),
                    },
                }
            )
        return {"chunks": normalised, "count": len(normalised)}
