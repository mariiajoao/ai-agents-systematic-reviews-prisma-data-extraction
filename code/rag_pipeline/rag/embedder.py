"""
LocalEmbedder - sentence-transformers wrapper with disk caching.
"""

import hashlib
import json
import logging
import math
from functools import lru_cache

from ..contracts import embedding_identity, canonical_hash
from ingestion_pipeline.contracts import atomic_json, artifact_lock

from pathlib import Path
from typing import Dict, List, Optional

logger = logging.getLogger(__name__)


@lru_cache(maxsize=2)
def _load_encoder(model_source: str, device: str, local: bool, revision, identity: str):
    """
    Reuse one encoder per immutable model contract within the process.
    """
    from sentence_transformers import SentenceTransformer
    if local:
        return SentenceTransformer(model_source, device=device, local_files_only=True)
    return SentenceTransformer(model_source, device=device, revision=revision)


class LocalEmbedder:
    """
    Wraps sentence-transformers for text embeddings with disk caching.
    """
    def __init__(self, config: dict, cache_config: Optional[dict] = None, cache_dir: Optional[Path] = None):
        try:
            from sentence_transformers import SentenceTransformer  # type: ignore
        except ImportError as exc:
            raise ImportError(
                "sentence-transformers is not installed.\n"
                "Run: pip install sentence-transformers"
            ) from exc

        import torch

        self.config = config
        self.identity = embedding_identity(config)
        self.identity_hash = canonical_hash(self.identity)
        self.model_name = config["model_name"]
        self.local_model_path = config.get("local_model_path")
        self.query_instruction = config.get("query_instruction", "")
        self.encode_batch_size = config.get("encode_batch_size", 64)
        self.normalize = config.get("normalize_embeddings", True)

        device = "cpu"
        if config.get("use_gpu", True):
            if torch.cuda.is_available():
                device = "cuda"
            elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                device = "mps"

        model_source = self.local_model_path or self.model_name
        logger.info("Loading embedding model '%s' on %s…", model_source, device)
        if self.local_model_path:
            model_path = Path(self.local_model_path).expanduser().resolve()
            if not model_path.exists():
                raise FileNotFoundError(
                    f"Local embedding model not found at {model_path}. "
                    "Set EMBEDDING_MODEL_PATH to a valid local model directory "
                    "or leave it unset when Hugging Face access is available."
                )
            self._model = _load_encoder(str(model_path), device, True, config.get("revision"), self.identity_hash)
        else:
            self._model = _load_encoder(self.model_name, device, False, config.get("revision"), self.identity_hash)
        if config.get("max_seq_length"):
            self._model.max_seq_length = int(config["max_seq_length"])
        self.identity = embedding_identity(config)
        self.identity_hash = canonical_hash(self.identity)
        logger.info("Model loaded.")

        # Disk cache
        self._cache_enabled = (cache_config or {}).get("enabled", False)
        self._cache: Dict[str, List[float]] = {}
        self._cache_path: Optional[Path] = None
        self._cache_dirty = False

        if self._cache_enabled and cache_dir and cache_config:
            self._cache_path = Path(cache_dir) / cache_config["cache_file"]
            self._load_cache()

    # Public API
    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """
        Encode a list of document chunks (no instruction prefix).
        Returns a list of embedding vectors in the same order as "texts".
        """
        return self._embed(texts, is_query=False)

    def embed_query(self, text: str) -> List[float]:
        """
        Encode a single query string (instruction prefix applied for BGE).
        Returns a single embedding vector.
        """
        return self._embed([text], is_query=True)[0]

    def embed_queries(self, texts: List[str]) -> List[List[float]]:
        """
        Encode multiple query strings in one batched call.
        Useful for multi-query / RRF retrieval.
        """
        return self._embed(texts, is_query=True)

    @property
    def embedding_dim(self) -> int:
        """
        Return the dimensionality of the embedding vectors.
        """
        return self._model.get_sentence_embedding_dimension()

    # Internal helpers

    def _embed(self, texts: List[str], is_query: bool) -> List[List[float]]:
        """
        Encode "texts", serving cached vectors where available and only
        calling the model for uncached ones.
        """
        if not texts:
            return []

        task = "query" if is_query else "doc"
        all_embeddings: List[Optional[List[float]]] = [None] * len(texts)

        uncached_indices: List[int] = []
        for i, text in enumerate(texts):
            key = self._make_key(text, task)
            if self._cache_enabled and key in self._cache and self._valid_vector(self._cache[key]):
                all_embeddings[i] = self._cache[key]
            else:
                uncached_indices.append(i)

        if uncached_indices:
            uncached_texts = [texts[i] for i in uncached_indices]

            if is_query and self.query_instruction:
                encode_texts = [self.query_instruction + t for t in uncached_texts]
            else:
                encode_texts = uncached_texts

            # Never silently truncate a document during embedding.
            # Chunking must respect this encoder's actual tokenizer, not just the LLM tokenizer.
            if hasattr(self._model, "tokenizer") and hasattr(self._model, "max_seq_length"):
                for value in encode_texts:
                    tokens = self._model.tokenizer.encode(value, add_special_tokens=True, truncation=False)
                    if len(tokens) > self._model.max_seq_length:
                        raise ValueError("Embedding input exceeds encoder token limit; rebuild chunks with encoder-aware limits")
            vecs = self._model.encode(
                encode_texts,
                batch_size=self.encode_batch_size,
                normalize_embeddings=self.normalize,
                show_progress_bar=False,
                convert_to_numpy=True,
            )

            for local_i, global_i in enumerate(uncached_indices):
                vec = vecs[local_i].tolist()
                if not self._valid_vector(vec):
                    raise ValueError("Encoder returned invalid embedding vector")
                all_embeddings[global_i] = vec
                if self._cache_enabled:
                    key = self._make_key(texts[global_i], task)
                    self._cache[key] = vec
                    self._cache_dirty = True

            if self._cache_enabled and self._cache_dirty:
                self._save_cache()

        return all_embeddings  # type: ignore[return-value]

    def _valid_vector(self, value) -> bool:
        return isinstance(value, list) and len(value) == self.embedding_dim and all(isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) for x in value)

    # Cache
    def _make_key(self, text: str, task: str) -> str:
        contract = {"identity": self.identity_hash, "model": self.model_name, "local_model_path": self.local_model_path,
                    "instruction": self.query_instruction, "normalize": self.normalize,
                    "task": task, "text": text}
        return hashlib.sha256(json.dumps(contract, sort_keys=True).encode()).hexdigest()

    def _load_cache(self) -> None:
        if self._cache_path and self._cache_path.exists():
            try:
                with open(self._cache_path, "r", encoding="utf-8") as fh:
                    loaded = json.load(fh)
                if not isinstance(loaded, dict):
                    raise ValueError("Embedding cache must be an object")
                self._cache = {key: vector for key, vector in loaded.items() if isinstance(key, str) and self._valid_vector(vector)}
                logger.info(
                    "Loaded %d cached embeddings from %s.",
                    len(self._cache),
                    self._cache_path,
                )
            except Exception as exc:
                logger.warning("Could not load embedding cache: %s", exc)
                self._cache = {}

    def _save_cache(self) -> None:
        if self._cache_path:
            try:
                self._cache_path.parent.mkdir(parents=True, exist_ok=True)
                with artifact_lock(self._cache_path.parent / ".locks" / "embeddings_cache.lock"):
                    try:
                        existing = json.loads(self._cache_path.read_text(encoding="utf-8")) if self._cache_path.exists() else {}
                    except (OSError, ValueError):
                        existing = {}
                    if not isinstance(existing, dict):
                        existing = {}
                    existing.update(self._cache)
                    atomic_json(self._cache_path, existing)
                self._cache_dirty = False
            except Exception as exc:
                logger.warning("Could not save embedding cache: %s", exc)
