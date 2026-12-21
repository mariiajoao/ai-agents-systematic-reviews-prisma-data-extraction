"""
Share equivalent layout work only within a document ingestion.
"""

import json
import pymupdf4llm


def document_layout(doc):
    cached = getattr(doc, '_pipeline_layout', None)
    if cached is None:
        cached = json.loads(pymupdf4llm.to_json(doc))
        doc._pipeline_layout = cached
    return cached


def table_regions(page, clip=None):
    cache = getattr(page.parent, '_pipeline_table_regions', None)
    if cache is None:
        cache = {}
        page.parent._pipeline_table_regions = cache
    identity = (page.number, tuple(clip) if clip is not None else None)
    if identity not in cache:
        cache[identity] = page.find_tables(clip=clip) if clip is not None else page.find_tables()
    return cache[identity]
