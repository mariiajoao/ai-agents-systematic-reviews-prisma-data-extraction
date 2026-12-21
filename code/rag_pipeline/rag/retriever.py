"""
Retriever - semantic search with optional Reciprocal Rank Fusion (RRF).
"""

import chromadb
import logging
import math
import json
import re

from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .embedder import LocalEmbedder
from ..contracts import embedding_identity, canonical_hash
from ingestion_pipeline.contracts import verify_artifact_inventory

logger = logging.getLogger(__name__)


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        if value is None or isinstance(value, bool):
            return default
        result = float(value)
        return result if math.isfinite(result) else default
    except (TypeError, ValueError, OverflowError):
        return default


class Retriever:
    """
    Hybrid semantic + lexical retrieval from a per-paper ChromaDB collection.
    """
    def __init__(self, paper_output_dir: Path, embedding_config: dict, chroma_config: dict, retrieval_config: dict, cache_config: Optional[dict] = None):
        self.output_dir = Path(paper_output_dir)
        self.paper_id = self.output_dir.name
        self.retrieval_config = retrieval_config
        self.mode = retrieval_config.get("mode", "hybrid")
        if self.mode not in {"hybrid", "dense_only", "lexical_only"}:
            raise ValueError(f"Unknown retrieval mode: {self.mode}")

        # Embedder
        self.embedder = None if self.mode == "lexical_only" else LocalEmbedder(
            config=embedding_config,
            cache_config=cache_config,
            cache_dir=self.output_dir,
        )

        # ChromaDB
        chroma_dir = self.output_dir / chroma_config["persist_dir"]
        if not chroma_dir.exists():
            raise FileNotFoundError(
                f"ChromaDB store not found at '{chroma_dir}'. "
                "Run the RAG indexing pipeline first (run_rag_pipeline.py)."
            )

        self.client = chromadb.PersistentClient(path=str(chroma_dir))
        manifest_path = self.output_dir / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
        indexed = manifest.get("rag_pipeline", {})
        self._artifact_generation = manifest.get("pipeline", {}).get("generation")
        self._published_collection = indexed.get("collection")
        collection_name = indexed.get("collection", f"paper_{self.paper_id}")
        if not indexed.get("input_fingerprint") and not retrieval_config.get("allow_legacy_index", False):
            raise ValueError("Index has no verified identity contract; rebuild it with run_rag_pipeline")
        if indexed.get("input_fingerprint") and not verify_artifact_inventory(self.output_dir, manifest):
            raise ValueError("Ingestion artefacts changed after indexing; rerun ingestion/RAG")
        try:
            self.collection = self.client.get_collection(name=collection_name)
        except Exception:
            raise ValueError(
                f"Collection '{collection_name}' not found. "
                "Run the RAG indexing pipeline first (run_rag_pipeline.py)."
            )

        metadata = self.collection.metadata or {}
        expected_identity = canonical_hash(embedding_identity(embedding_config))
        actual_identity = metadata.get("embedding_identity")
        if actual_identity and actual_identity != expected_identity:
            raise ValueError("Embedding configuration/model differs from the indexed generation; rebuild index or use its exact configuration")
        if not actual_identity and metadata.get("embedding_model") != embedding_config["model_name"]:
            raise ValueError("Embedding model differs from legacy index")
        if self.embedder is not None and metadata.get("embedding_dim") != self.embedder.embedding_dim:
            raise ValueError("Embedding dimension differs from index")
        self.distance_metric = metadata.get("hnsw:space", "cosine")
        if self.distance_metric != chroma_config.get("distance_metric", "cosine"):
            raise ValueError("Distance metric differs from index")
        self._lexical_rows_cache: Dict[str, List[Dict[str, Any]]] = {}
        self._lexical_stats_cache: Dict[str, Tuple[Dict[str, int], int]] = {}

    # Public API
    def retrieve(
        self,
        query: str,
        top_k: Optional[int] = None,
        content_type: Optional[str] = None,
        section_filter: Optional[List[str]] = None,
    ) -> List[Dict[str, Any]]:
        """Hybrid semantic + lexical retrieval for one query."""
        return self.retrieve_multi(
            [query], top_k=top_k, content_type=content_type,
            section_filter=section_filter,
        )

    def retrieve_multi(
        self,
        queries: List[str],
        top_k: Optional[int] = None,
        content_type: Optional[str] = None,
        section_filter: Optional[List[str]] = None,
    ) -> List[Dict[str, Any]]:
        """
        High-recall hybrid retrieval followed by lightweight reranking.
        """
        self._assert_generation()
        cleaned_queries = self._clean_queries(queries)
        if not cleaned_queries:
            return []

        k = int(top_k or self.retrieval_config["top_k"])
        total = self.collection.count()
        if total == 0:
            return []

        where = self._build_where(content_type, section_filter)
        multiplier = max(2, int(self.retrieval_config.get("candidate_multiplier", 8)))
        candidate_k = min(max(k * multiplier, k), total)

        semantic_results = {}
        if self.mode != "lexical_only":
            query_embeddings = self.embedder.embed_queries(cleaned_queries)
            query_kwargs: Dict[str, Any] = {
                "query_embeddings": query_embeddings,
                "n_results": candidate_k,
                "include": ["documents", "metadatas", "distances"],
            }
            if where is not None:
                query_kwargs["where"] = where
            try:
                semantic_results = self.collection.query(**query_kwargs)
            except Exception as exc:
                logger.error("ChromaDB multi-query failed: %s", exc)
                raise

        cache_key = self._where_cache_key(where)
        lexical_rows = self._get_lexical_rows(where, cache_key)
        doc_frequency, corpus_size = (self._get_lexical_stats(cache_key, lexical_rows)
                                      if self.mode != "dense_only" else ({}, len(lexical_rows)))

        per_query: List[Dict[str, Dict[str, Any]]] = []
        lexical_scores = {}
        for qi, query in enumerate(cleaned_queries):
            qrecords: Dict[str, Dict[str, Any]] = {}
            docs = semantic_results.get("documents", [[]])[qi] if semantic_results.get("documents") else []
            metas = semantic_results.get("metadatas", [[]])[qi] if semantic_results.get("metadatas") else []
            dists = semantic_results.get("distances", [[]])[qi] if semantic_results.get("distances") else []
            ids = semantic_results.get("ids", [[]])[qi] if semantic_results.get("ids") else []

            for rank, (doc, meta, dist) in enumerate(zip(docs, metas, dists), start=1):
                cid = str(ids[rank - 1]) if rank - 1 < len(ids) else self._fallback_id(meta or {}, rank - 1)
                distance = float(dist)
                similarity = max(0.0, min(1.0, 1.0 - distance)) if self.distance_metric == "cosine" else 1.0 / (1.0 + max(0.0, distance))
                qrecords[cid] = {
                    "id": cid,
                    "text": doc or "",
                    "metadata": meta or {},
                    "semantic_score": similarity,
                    "semantic_rank": rank,
                }

            if self.mode != "dense_only":
                qtokens = self._lexical_tokens(query)
                qcompact = self._compact(query)
                lexical_scored: List[Tuple[float, str, Dict[str, Any]]] = []
                for row in lexical_rows:
                    lex = self._lexical_score(query, row.get("text", ""), qtokens, qcompact, doc_frequency, corpus_size, prepared=row)
                    if lex > 0.0:
                        lexical_scored.append((lex, str(row["id"]), row))
                lexical_scored.sort(key=lambda x: x[0], reverse=True)
                lexical_scores[qi] = lexical_scored
                lexical_limit = min(candidate_k, len(lexical_scored))
                for lex_rank, (lex, cid, row) in enumerate(lexical_scored[:lexical_limit], start=1):
                    rec = qrecords.get(cid)
                    if rec is None:
                        rec = {"id": cid, "text": row.get("text", ""), "metadata": row.get("metadata", {})}
                        qrecords[cid] = rec
                    rec["lexical_score"] = lex
                    rec["lexical_rank"] = lex_rank
            per_query.append(qrecords)

        rrf_k = float(self.retrieval_config.get("rrf_k", 40))
        sem_weight = float(self.retrieval_config.get("semantic_weight", 0.62))
        lex_weight = float(self.retrieval_config.get("lexical_weight", 0.38))
        if self.mode == "dense_only":
            sem_weight, lex_weight = 1.0, 0.0
        elif self.mode == "lexical_only":
            sem_weight, lex_weight = 0.0, 1.0
        candidates: Dict[str, Dict[str, Any]] = {}

        for qi, qrecords in enumerate(per_query):
            for cid, rec in qrecords.items():
                item = candidates.setdefault(cid, {
                    "id": cid,
                    "text": rec.get("text", ""),
                    "metadata": rec.get("metadata", {}),
                    "semantic_score": 0.0,
                    "lexical_score": 0.0,
                    "semantic_ranks": [],
                    "lexical_ranks": [],
                    "query_indices": [],
                })
                # Prefer the populated text/metadata record.
                if rec.get("text"):
                    item["text"] = rec["text"]
                if rec.get("metadata"):
                    item["metadata"] = rec["metadata"]
                if rec.get("semantic_rank") is not None:
                    item["semantic_ranks"].append((qi, int(rec["semantic_rank"])))
                    item["semantic_score"] = max(_safe_float(item["semantic_score"]), _safe_float(rec.get("semantic_score", 0.0)))
                if rec.get("lexical_rank") is not None:
                    item["lexical_ranks"].append((qi, int(rec["lexical_rank"])))
                    item["lexical_score"] = max(_safe_float(item["lexical_score"]), _safe_float(rec.get("lexical_score", 0.0)))
                item["query_indices"].append(qi)

        for item in candidates.values():
            sem_rrf = sum(1.0 / (rrf_k + rank) for _, rank in item["semantic_ranks"])
            lex_rrf = sum(1.0 / (rrf_k + rank) for _, rank in item["lexical_ranks"])
            # RRF combines rankings; the raw hybrid scores remain diagnostic and
            # are used by the second-stage reranker.
            item["rrf_score"] = sem_weight * sem_rrf + lex_weight * lex_rrf
            item["query_coverage"] = len(set(item["query_indices"])) / max(1, len(cleaned_queries))

        # Lightweight second-stage reranker.
        ranked = list(candidates.values())
        query_token_cache = [(q, self._lexical_tokens(q), self._compact(q)) for q in cleaned_queries]
        fieldless_section_boost = float(self.retrieval_config.get("section_boost", 0.05))
        priority_sections = [str(x).lower() for x in self.retrieval_config.get("priority_sections", [])]
        excluded_sections = [str(x).lower() for x in self.retrieval_config.get("excluded_sections", [])]
        for item in ranked:
            meta = item.get("metadata") or {}
            section = str(meta.get("section", "")).lower()
            ctype = str(meta.get("content_type", "narrative")).lower()
            section_signal = fieldless_section_boost if any(x in section for x in priority_sections) else 0.0
            if any(x in section for x in excluded_sections):
                section_signal -= fieldless_section_boost
            content_signal = {"tabular": 0.025, "narrative": 0.0, "figure_caption": -0.01}.get(ctype, 0.0)
            # Max lexical/semantic relevance is robust when queries are intentionally complementary; coverage is only a modest bonus.
            relevance = (0.52 * _safe_float(item.get("semantic_score", 0.0)) + 0.30 * _safe_float(item.get("lexical_score", 0.0))
                         if self.mode == "hybrid" else 0.82 * _safe_float(item.get(
                             "semantic_score" if self.mode == "dense_only" else "lexical_score", 0.0)))
            item["retrieval_mode"] = self.mode
            fusion = min(1.0, _safe_float(item.get("rrf_score", 0.0)) * (rrf_k + 1.0))
            coverage = _safe_float(item.get("query_coverage", 0.0))
            item["rerank_score"] = 0.58 * relevance + 0.25 * min(1.0, fusion) + 0.09 * coverage + 0.08 * max(0.0, section_signal + content_signal)
            item["retrieval_score"] = item["rerank_score"]
            item["score"] = item["rerank_score"]
            item["semantic_score"] = round(_safe_float(item.get("semantic_score", 0.0)), 4)
            item["lexical_score"] = round(_safe_float(item.get("lexical_score", 0.0)), 4)
            item["rrf_score"] = round(_safe_float(item.get("rrf_score", 0.0)), 6)
            item["query_coverage"] = round(coverage, 4)

        ranked.sort(key=lambda x: float(x.get("rerank_score", 0.0)), reverse=True)

        # Recall reserve: retain the strongest exact lexical evidence for a small number of queries.
        # This is a recall safety-net, not a correctness rule.
        reserve_per_query = max(0, int(self.retrieval_config.get("lexical_reserve_per_query", 1)))
        reserve_floor = max(0.0, min(0.95, float(self.retrieval_config.get("lexical_reserve_floor", 0.48))))
        if reserve_per_query and self.mode == "hybrid":
            by_id = {str(x["id"]): x for x in ranked}
            for qi, query in enumerate(cleaned_queries):
                for lex, cid, row in lexical_scores.get(qi, [])[:reserve_per_query]:
                    cid = str(row["id"])
                    item = by_id.get(cid)
                    if item is None:
                        item = {key: value for key, value in row.items() if not key.startswith("_lexical_")}
                        item.update({"semantic_score": 0.0, "lexical_score": float(lex), "rrf_score": 0.0, "query_coverage": 1.0 / max(1, len(cleaned_queries))})
                        item["rerank_score"] = reserve_floor * float(lex)
                        item["score"] = item["rerank_score"]
                        item["retrieval_score"] = item["score"]
                        item["lexical_reserve"] = True
                        item["lexical_reserve_query_index"] = qi
                        ranked.append(item)
                        by_id[cid] = item
                    else:
                        item["lexical_reserve"] = True
                        item.setdefault("lexical_reserve_query_index", qi)
                        item["score"] = max(_safe_float(item.get("score", 0.0)), reserve_floor * float(lex))
                        item["retrieval_score"] = item["score"]
            ranked.sort(key=lambda x: float(x.get("score", 0.0)), reverse=True)

        # Build local evidence windows around only the strongest hits.
        # The window is attached to the seed rather than emitted as extra competing candidates, preventing neighbour chunks from crowding out direct hits.
        ranked = self._attach_evidence_windows(ranked, lexical_rows, k)
        return self._post_process_items(ranked, top_k=k)

    @staticmethod
    def _where_cache_key(where: Optional[Dict[str, Any]]) -> str:
        return repr(where)

    def _get_lexical_rows(self, where: Optional[Dict[str, Any]], cache_key: str) -> List[Dict[str, Any]]:
        if cache_key not in self._lexical_rows_cache:
            all_rows = self.collection.get(where=where, include=["documents", "metadatas"])
            self._lexical_rows_cache[cache_key] = [
                {"id": cid, "text": doc or "", "metadata": meta or {}}
                for cid, doc, meta in zip(
                    all_rows.get("ids", []),
                    all_rows.get("documents", []),
                    all_rows.get("metadatas", []),
                )
            ]
            for row in self._lexical_rows_cache[cache_key]:
                row["_lexical_tokens"] = set(self._lexical_tokens(row["text"]))
                row["_lexical_lower"] = row["text"].lower()
                row["_lexical_compact"] = self._compact(row["text"])
        return self._lexical_rows_cache[cache_key]

    def _get_lexical_stats(self, cache_key: str, lexical_rows: List[Dict[str, Any]]) -> Tuple[Dict[str, int], int]:
        if cache_key not in self._lexical_stats_cache:
            doc_frequency: Dict[str, int] = defaultdict(int)
            for row in lexical_rows:
                for token in set(self._lexical_tokens(row["text"])):
                    doc_frequency[token] += 1
            self._lexical_stats_cache[cache_key] = (dict(doc_frequency), len(lexical_rows))
        return self._lexical_stats_cache[cache_key]

    @staticmethod
    def _clean_queries(queries: List[str]) -> List[str]:
        out, seen = [], set()
        for query in queries or []:
            if not isinstance(query, str):
                continue
            query = " ".join(query.split()).strip()
            key = query.lower()
            if query and key not in seen:
                seen.add(key)
                out.append(query)
        return out[:32]

    @staticmethod
    def _compact(text: str) -> str:
        return "".join(ch for ch in (text or "").lower() if ch.isalnum())

    @staticmethod
    def _lexical_tokens(text: str) -> List[str]:
        import re
        normalized = (text or "").lower()
        # Keep identifiers, numbers, decimal values and common scientific punctuation together instead of destroying them during tokenisation.
        tokens = re.findall(r"(?:[a-z]+\d+[a-z0-9]*|\d+(?:[.,]\d+)?|[a-z]{2,}(?:-[a-z0-9]+)*|[a-z0-9]+)", normalized)
        stop = {
            "a", "an", "and", "are", "as", "at", "be", "by", "for", "from",
            "in", "is", "it", "of", "on", "or", "the", "to", "with", "what",
            "which", "where", "how", "this", "that", "value", "evidence", "exact",
            "reported", "information", "field", "document", "study", "paper",
        }
        return [t for t in tokens if len(t) > 1 and t not in stop]

    @staticmethod
    def _lexical_variants(token: str) -> set[str]:
        """
        Return conservative word-form variants for lexical retrieval.
        """
        token = str(token or "").lower().strip()
        if not token:
            return set()
        variants = {token}
        if len(token) >= 3:
            variants.add(token + "s")
        if len(token) >= 4:
            variants.add(token + "ed")
            variants.add(token + "ing")
        if token.endswith("y") and len(token) >= 4:
            variants.add(token[:-1] + "ies")
        if token.endswith("e") and len(token) >= 4:
            variants.add(token[:-1] + "ed")
            variants.add(token[:-1] + "ing")
        return variants

    @classmethod
    def _token_matches(cls, query_token: str, document_tokens: set[str], document_lower: str, document_compact: str) -> bool:
        """
        Match a query token against exact and conservative inflected forms.
        """
        variants = cls._lexical_variants(query_token)
        if any(v in document_tokens for v in variants):
            return True
        # For hyphenated/compact text, keep the old substring behaviour as a fallback.
        # This also tolerates PDF/OCR joining around punctuation.
        return any(v in document_lower or v in document_compact for v in variants)

    def _lexical_score(self, query: str, text: str, query_tokens: List[str], query_compact: str, doc_frequency: Optional[Dict[str, int]] = None, corpus_size: int = 0, prepared: Optional[dict] = None) -> float:
        if not text or not query_tokens:
            return 0.0
        doc_lower = prepared["_lexical_lower"] if prepared and "_lexical_lower" in prepared else text.lower()
        doc_tokens = prepared["_lexical_tokens"] if prepared and "_lexical_tokens" in prepared else set(self._lexical_tokens(text))
        doc_compact = prepared["_lexical_compact"] if prepared and "_lexical_compact" in prepared else self._compact(text)
        token_hits = 0.0
        total_weight = 0.0
        df = doc_frequency or {}
        n_docs = max(1, corpus_size)
        for token in query_tokens:
            # IDF prevents very common words from dominating long schema descriptions, while rare identifiers/numbers remain strong.
            # The document-frequency estimate uses the exact query token; conservative inflected-form matching below improves recall.
            idf = 1.0 + max(0.0, __import__("math").log((n_docs + 1) / (df.get(token, 0) + 1)))
            weight = idf * (1.0 + min(1.5, len(token) / 8.0))
            total_weight += weight
            if self._token_matches(token, doc_tokens, doc_lower, doc_compact):
                token_hits += weight
        token_score = token_hits / total_weight if total_weight else 0.0
        phrase = 1.0 if query.lower().strip() in doc_lower else 0.0
        compact_phrase = 1.0 if query_compact and query_compact in doc_compact else 0.0
        # Exact phrase matches remain a strong signal, especially for labels, names and structured values.
        return min(1.0, 0.68 * token_score + 0.22 * phrase + 0.10 * compact_phrase)

    @staticmethod
    def _fallback_id(meta: Dict[str, Any], idx: int) -> str:
        return (
            str(meta.get("source_file", "")) + "|" +
            str(meta.get("chunk_index", meta.get("sub_chunk", meta.get("fig_id", idx))))
        )

    def _attach_evidence_windows(self, ranked: List[Dict[str, Any]], all_rows: List[Dict[str, Any]], top_k: int) -> List[Dict[str, Any]]:
        """
        Attach small local context windows to strong retrieval hits.
        """
        distance = max(0, int(self.retrieval_config.get("neighbour_chunks", 1)))
        if distance <= 0 or not ranked or not all_rows:
            return ranked

        by_stream = defaultdict(lambda: defaultdict(list))
        for row in all_rows:
            meta = row.get("metadata") or {}
            stream = (str(meta.get("source_file", "")), str(meta.get("content_type", "")))
            raw_index = meta.get("chunk_index", meta.get("sub_chunk", meta.get("figure_number")))
            try:
                idx = int(raw_index)
            except (TypeError, ValueError):
                continue
            by_stream[stream][idx].append(row)

        seed_count = min(len(ranked), max(3, top_k // 2))
        for seed in ranked[:seed_count]:
            meta = seed.get("metadata") or {}
            stream = (str(meta.get("source_file", "")), str(meta.get("content_type", "")))
            raw_index = meta.get("chunk_index", meta.get("sub_chunk", meta.get("figure_number")))
            try:
                center = int(raw_index)
            except (TypeError, ValueError):
                continue
            window: List[Dict[str, Any]] = []
            seen = set()
            for idx in range(center - distance, center + distance + 1):
                for row in by_stream.get(stream, {}).get(idx, []):
                    rmeta = row.get("metadata") or {}
                    # Narrative neighbours must remain on the same page.
                    # Table variants remain associated with their explicit row/column.
                    if rmeta.get("page") != meta.get("page"):
                        continue
                    identifier = str(row.get("id", ""))
                    if identifier in seen or self._section_is_excluded(rmeta.get("section", "")):
                        continue
                    seen.add(identifier)
                    window.append({"id": identifier, "text": str(row.get("text", "")), "location": {
                        key: rmeta.get(key) for key in ("page", "section", "source_file", "table_id", "table_row", "table_column", "content_type")
                    }})
                    window[-1]["location"]["chunk_index"] = rmeta.get("chunk_index", rmeta.get("sub_chunk", rmeta.get("figure_number")))
            if str(seed.get("id", "")) not in seen:
                window.insert(0, {"id": str(seed.get("id", "")), "text": str(seed.get("text", "")),
                                  "location": {**meta, "chunk_index": center}})
            if window:
                window.sort(key=lambda x: (x["location"].get("chunk_index") is None, x["location"].get("chunk_index") or 0))
                seed["evidence_window"] = window
                seed["window_size"] = len(window)
        return ranked

    def _section_is_excluded(self, section) -> bool:
        parts = [re.sub(r"^[\d.\s]+", "", part.strip().lower()) for part in str(section or "").split("|") if part.strip()]
        excluded = [str(value).lower().strip() for value in self.retrieval_config.get("excluded_sections", [])]
        return bool(parts) and all(any(part.startswith(value) for value in excluded if value) for part in parts)

    def _post_process_items(self, items: List[Dict[str, Any]], top_k: int) -> List[Dict[str, Any]]:
        excluded = [str(x).lower() for x in self.retrieval_config.get("excluded_sections", [])]
        priority_sections = [str(x).lower() for x in self.retrieval_config.get("priority_sections", [])]
        section_boost = float(self.retrieval_config.get("section_boost", 0.05))
        min_score = float(self.retrieval_config.get("min_score", 0.0))
        out = []
        for item in items:
            section = str((item.get("metadata") or {}).get("section", "")).lower()
            sections = [part.strip() for part in section.split("|") if part.strip()]
            if self._section_is_excluded(section):
                continue
            score = _safe_float(item.get("score", 0.0))
            if any(prio in section for prio in priority_sections):
                score = min(1.0, score + section_boost)
            if score < min_score:
                continue
            item = dict(item)
            item["score"] = round(score, 4)
            item["rerank_score"] = round(score, 4)
            item["retrieval_score"] = round(score, 4)
            out.append(item)
        out.sort(key=lambda x: x.get("score", 0.0), reverse=True)

        # Preserve a small lexical-recall reserve after the normal score cut.
        reserve_limit = max(0, int(self.retrieval_config.get("lexical_reserve_max_items", 3)))
        if reserve_limit and self.mode == "hybrid" and len(out) > top_k:
            selected = out[:top_k]
            selected_ids = {str(x.get("id")) for x in selected}
            reserves = [
                x for x in out[top_k:]
                if x.get("lexical_reserve") and str(x.get("id")) not in selected_ids
            ][:reserve_limit]
            for reserve in reserves:
                if len(selected) < top_k:
                    selected.append(reserve)
                    selected_ids.add(str(reserve.get("id")))
                    continue
                # Replace the weakest ordinary item, never another reserve.
                replace_idx = next(
                    (i for i in range(len(selected) - 1, -1, -1) if not selected[i].get("lexical_reserve")),
                    None,
                )
                if replace_idx is None:
                    break
                selected[replace_idx] = reserve
                selected_ids.add(str(reserve.get("id")))
                selected.sort(key=lambda x: x.get("score", 0.0), reverse=True)
            return selected[:top_k]
        return out[:top_k]

    def retrieve_for_field(self, prisma_field: str) -> List[Dict[str, Any]]:
        """
        Convenience wrapper: use the field text directly as the query.
        """
        return self.retrieve(query=prisma_field)

    def _assert_generation(self) -> None:
        """
        Long-lived retrievers cannot silently mix a newly published document.
        """
        try:
            manifest = json.loads((self.output_dir / "manifest.json").read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise RuntimeError("Document generation is unavailable during publication; retry retrieval") from exc
        if (manifest.get("pipeline", {}).get("generation") != self._artifact_generation
                or manifest.get("rag_pipeline", {}).get("collection") != self._published_collection):
            raise RuntimeError("Document/index generation changed; recreate the retriever before continuing")

    def get_all_chunks(self) -> List[Dict[str, Any]]:
        """
        Return every chunk in the collection, in document order (page, then chunk/sub-chunk/figure index), with NO similarity search involved.
        """
        self._assert_generation()
        total = self.collection.count()
        if total == 0:
            return []

        raw = self.collection.get(include=["documents", "metadatas"])
        ids = raw.get("ids", [])
        docs = raw.get("documents", [])
        metas = raw.get("metadatas", [])

        chunks = [
            {"id": cid, "text": doc, "metadata": meta}
            for cid, doc, meta in zip(ids, docs, metas)
        ]
        chunks.sort(key=self._document_order_key)
        return chunks

    # Helpers
    @staticmethod
    def _build_where(content_type: Optional[str], section_filter: Optional[List[str]]) -> Optional[Dict]:
        clauses = []
        if content_type:
            clauses.append({"content_type": {"$eq": content_type}})
        if section_filter:
            clauses.append({"section": {"$in": section_filter}})
        if not clauses:
            return None
        if len(clauses) == 1:
            return clauses[0]
        return {"$and": clauses}

    @staticmethod
    def _document_order_key(chunk: Dict[str, Any]) -> Tuple[int, int]:
        """
        Sort key used by get_all_chunks(): (page, within-page order).
        """
        meta = chunk.get("metadata", {}) or {}

        page = meta.get("page", 0)
        try:
            page = int(page)
        except (TypeError, ValueError):
            page = 0

        order = meta.get(
            "chunk_index", meta.get("sub_chunk", meta.get("figure_number", 0))
        )
        try:
            order = int(order)
        except (TypeError, ValueError):
            order = 0

        return (page, order)
