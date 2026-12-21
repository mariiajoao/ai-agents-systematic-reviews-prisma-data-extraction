"""
RAG components; optional model/storage dependencies load only when requested.
"""

from importlib import import_module

__all__ = ['LocalEmbedder', 'Chunker', 'Indexer', 'Retriever']
_COMPONENTS = {'LocalEmbedder': 'embedder', 'Chunker': 'chunker', 'Indexer': 'indexer', 'Retriever': 'retriever'}


def __getattr__(name):
    if name not in _COMPONENTS:
        raise AttributeError(name)
    value = getattr(import_module('.' + _COMPONENTS[name], __name__), name)
    globals()[name] = value
    return value
