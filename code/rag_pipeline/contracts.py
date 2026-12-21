"""
Identity and publication contracts for immutable RAG index generations.
"""
from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
from functools import lru_cache
from pathlib import Path

from ingestion_pipeline.contracts import file_sha256, artifact_inventory, atomic_json, artifact_lock


def canonical_hash(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str, ensure_ascii=False).encode()).hexdigest()


@lru_cache(maxsize=4096)
def _asset_digest(path: str, size: int, modified: int, changed: int) -> str:
    return file_sha256(Path(path))


def _model_digest(path: Path) -> str:
    stat = path.stat()
    return _asset_digest(str(path.resolve()), stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)


def _model_assets(path: Path) -> dict[str, str]:
    """
    Hash encoder assets, excluding download/version-control bookkeeping.

    Prune operational directories before traversal: they may be unreadable to the runtime user and changes to them do not change the loaded encoder.
    Errors reading actual model assets must still fail identity verification.
    """
    excluded = {'.cache', '.git', '__pycache__'}
    suffixes = {'.json', '.safetensors', '.bin', '.pth', '.txt', '.model'}

    def traversal_error(error: OSError) -> None:
        raise error

    files = {}
    for directory, subdirectories, filenames in os.walk(path, onerror=traversal_error):
        subdirectories[:] = sorted(name for name in subdirectories if name not in excluded)
        for name in sorted(filenames):
            file = Path(directory) / name
            if file.suffix in suffixes and file.is_file():
                files[str(file.relative_to(path))] = _model_digest(file)
    return dict(sorted(files.items()))


def embedding_identity(config: dict) -> dict:
    """
    A path/name alone is insufficient when an encoder is replaced in place.
    """
    packages = {}
    for name in ('sentence-transformers', 'transformers', 'torch'):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    identity = {'model_name': config['model_name'], 'revision': config.get('revision'),
                'normalize_embeddings': config.get('normalize_embeddings', True),
                'query_instruction': config.get('query_instruction', ''),
                'max_seq_length': config.get('max_seq_length'), 'packages': packages}
    local = config.get('local_model_path')
    if local:
        path = Path(local).expanduser().resolve()
        if not path.is_dir():
            raise FileNotFoundError(f'Embedding model directory does not exist: {path}')
        files = _model_assets(path)
        if not files:
            raise ValueError(f'Embedding model has no identifiable assets: {path}')
        identity['local_assets'] = files
    else:

        # Record the locally resolved Hugging Face snapshot whenever available.
        # A pinned revision remains the preferred reproducibility policy.
        try:
            from transformers.utils.hub import cached_file
            resolved = cached_file(config['model_name'], 'config.json', revision=config.get('revision'), local_files_only=True)
        except (ImportError, OSError, ValueError):
            resolved = None
        if resolved:
            config_path = Path(resolved)
            identity['resolved_assets'] = _model_assets(config_path.parent)
            if config_path.parent.parent.name == 'snapshots':
                identity['resolved_revision'] = config_path.parent.name
    return identity


def index_contract(paper_dir: Path, embedding_config: dict, chunking_config: dict, chroma_config: dict) -> dict:
    root = Path(__file__).resolve().parent
    implementation = {str(path.relative_to(root)): file_sha256(path) for path in sorted(root.rglob('*.py'))}
    return {'artifacts': artifact_inventory(paper_dir), 'embedding': embedding_identity(embedding_config),
            'chunking': chunking_config, 'distance_metric': chroma_config.get('distance_metric', 'cosine'),
            'implementation': implementation}


def index_cache_identity(paper_dir: Path, embedding_config: dict, retrieval_config: dict, chroma_config: dict) -> str:
    manifest = json.loads((Path(paper_dir) / 'manifest.json').read_text(encoding='utf-8'))
    return canonical_hash({'index': manifest.get('rag_pipeline'), 'embedding': embedding_identity(embedding_config),
                           'retrieval': retrieval_config, 'chroma': chroma_config})
