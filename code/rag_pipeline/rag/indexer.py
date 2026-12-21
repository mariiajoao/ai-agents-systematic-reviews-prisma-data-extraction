"""
Indexer - embeds chunks with LocalEmbedder and stores them in ChromaDB.
"""

import chromadb
import logging
import time
import uuid
import hashlib

from pathlib import Path
from typing import Any, Dict, List

from .embedder import LocalEmbedder

logger = logging.getLogger(__name__)


class Indexer:
    """
    Converts chunks -> local embeddings -> ChromaDB collection.
    One collection per paper, named "paper_{paper_id}".
    """
    def __init__(self, paper_output_dir: Path, embedding_config: dict, chroma_config: dict, cache_config: dict):
        self.output_dir = Path(paper_output_dir)
        self.paper_id = self.output_dir.name
        self.last_timings: Dict[str, Dict[str, Any]] = {}

        # Embedder (local, no API key needed)
        self.embedder = LocalEmbedder(
            config=embedding_config,
            cache_config=cache_config,
            cache_dir=self.output_dir,
        )

        # ChromaDB
        chroma_dir = self.output_dir / chroma_config["persist_dir"]
        chroma_dir.mkdir(parents=True, exist_ok=True)
        self.client = chromadb.PersistentClient(path=str(chroma_dir))

        # Each build is immutable. The manifest selects the published generation.
        collection_name = f"paper_{hashlib.sha256(self.paper_id.encode()).hexdigest()[:16]}_{uuid.uuid4().hex}"
        self.collection = self.client.create_collection(
            name=collection_name,
            metadata={
                "hnsw:space": chroma_config.get("distance_metric", "cosine"),
                "embedding_model": embedding_config["model_name"],
                "embedding_dim": self.embedder.embedding_dim,
                "embedding_identity": self.embedder.identity_hash,
            },
        )
        logger.info(
            "Created collection '%s' (dim=%d).",
            collection_name,
            self.embedder.embedding_dim,
        )

    # Public
    def index(self, chunks: List[Dict[str, Any]]) -> int:
        """
        Embed all chunks and upsert them into ChromaDB.
        Returns the number of stored chunks.
        """
        if not chunks:
            logger.warning("No chunks to index.")
            return 0

        ids = [ch["id"] for ch in chunks]
        texts = [ch["text"] for ch in chunks]
        metadatas = [self._sanitise_metadata(ch["metadata"]) for ch in chunks]

        logger.info("Embedding %d chunks…", len(texts))
        _t = time.perf_counter()
        embeddings = self.embedder.embed_documents(texts)
        self.last_timings["embedding"] = {"seconds": round(time.perf_counter() - _t, 3), "status": "completed", "items": len(texts)}
        logger.info(
            "Embeddings ready (dim=%d).",
            len(embeddings[0]) if embeddings else 0,
        )

        _t = time.perf_counter()
        self.collection.upsert(
            ids=ids,
            documents=texts,
            embeddings=embeddings,
            metadatas=metadatas,
        )
        self.last_timings["chroma_upsert"] = {"seconds": round(time.perf_counter() - _t, 3), "status": "completed", "items": len(texts)}

        _t = time.perf_counter()
        stored_count = self.collection.count()
        self.last_timings["chroma_count"] = {"seconds": round(time.perf_counter() - _t, 3), "status": "completed"}
        if stored_count != len(chunks):
            raise RuntimeError(f"Expected {len(chunks)} chunks, found {stored_count}")

        return stored_count

    def get_stats(self) -> Dict[str, Any]:
        return {
            "paper_id": self.paper_id,
            "total_chunks": self.collection.count(),
            "collection_name": self.collection.name,
            "embedding_model": self.embedder.model_name,
        }

    # Helpers

    @staticmethod
    def _sanitise_metadata(meta: Dict[str, Any]) -> Dict[str, Any]:
        """
        ChromaDB only accepts str/int/float/bool metadata values.
        """
        sanitised = {}
        for k, v in meta.items():
            if isinstance(v, (str, int, float, bool)):
                sanitised[k] = v
            else:
                sanitised[k] = str(v)
        return sanitised

