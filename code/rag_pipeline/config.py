"""
Configuration for RAG Pipeline.

Embedding: sentence-transformers (local).
Model default: "BAAI/bge-large-en-v1.5" (open-source).
Alternative lightweight: "all-mpnet-base-v2".
"""

# Embedding
EMBEDDING_CONFIG = {
    # HuggingFace model name (loaded via sentence-transformers)
    "model_name": "BAAI/bge-large-en-v1.5",

    # Optional local path.
    # When set, sentence-transformers loads the model from disk and does not contact Hugging Face at runtime.
    "local_model_path": __import__("os").environ.get("EMBEDDING_MODEL_PATH"),

    "revision": __import__("os").environ.get("EMBEDDING_MODEL_REVISION"),
    "query_instruction": "Represent this sentence for searching relevant passages: ",

    # Batch size for encode() calls
    "encode_batch_size": 64,

    # Normalize embeddings to unit length (required for cosine similarity)
    "normalize_embeddings": True,

    # Use GPU if available
    "use_gpu": True,
}

# ChromaDB
CHROMA_CONFIG = {
    # Directory relative to each paper output dir
    "persist_dir": "chroma_store",

    # Cosine distance
    "distance_metric": "cosine",
}

# Chunking
CHUNKING_CONFIG = {
    # Narrative text (sliding window)
    "text_chunk_size": 500,     # tokens per chunk
    "text_chunk_overlap": 80,   # overlap tokens between consecutive chunks

    # Tables
    # Row/cell chunks preserve labels; oversized content is fragmented with metadata.
    "table_max_tokens": 700,

    # Figures
    # Duplicate figures (same figure_number, different detector) are deduplicated:
    # keep the one with highest confidence; ties broken by preferring "nemotron".
    "dedup_figures": True,

    # LLM-side budget tokenizer; the actual encoder limit is checked separately.
    "tokenizer": "cl100k_base",
}

# Retrieval
RETRIEVAL_CONFIG = {
    "top_k": 12,

    # Retrieve a wider pool before final ranking so that high-recall lexical matches and less obvious semantic matches have a chance to survive.
    "candidate_multiplier": 10,

    # Hybrid semantic + lexical retrieval.

    # Section-aware boosting
    "priority_sections": ["methods", "results", "discussion", "conclusions"],
    "section_boost": 0.05,
    "excluded_sections": ["reference", "bibliography", "acknowledg"],

    # Minimum similarity score to return a chunk (post-boost).
    "min_score": 0.20,


    # Reciprocal Rank Fusion (RRF) for multi-query fusion.
    # k constant in the RRF formula
    "rrf_k": 40,

    # Hybrid retrieval: semantic similarity + exact/lexical matching.
    "semantic_weight": 0.62,
    "lexical_weight": 0.38,

    # Add neighbouring chunks around strong hits so facts split across chunk boundaries remain visible to the extraction agents.
    "neighbour_chunks": 1,

    # Preserve a small number of exact/lexical matches per query so that extraction-critical wording is not displaced by generic semantic hits.
    "lexical_reserve_per_query": 1,
    "lexical_reserve_floor": 0.48,
    "lexical_reserve_max_items": 3,
}

# Embedding cache
CACHE_CONFIG = {
    "enabled": True,
    "cache_file": "embeddings_cache.json",
}

# Logging
LOGGING_CONFIG = {
    "level": "INFO",
    "format": "%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    "console_format": "%(levelname)s - %(message)s",
}

