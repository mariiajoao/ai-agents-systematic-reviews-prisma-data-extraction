"""
MetadataExtractor

All 3 share the same output schema:
    {
        "file_name": str,
        "page_count": int,
        "file_size_bytes": int | None,
        "sha256": str | None,
        "title": str | None,
        "authors": str | None,
        "subject": str | None,
        "creator": str | None,
        "creationDate": str | None,
        "modDate": str | None,
        "strategy": str,
    }
"""

import fitz
import hashlib
import json
import logging
import pymupdf4llm

from pathlib import Path
from typing import Any, Dict, Optional

from ..config import METADATA_CONFIG, OUTPUT_CONFIG
from .base_extractor import BaseExtractor
from .layout import document_layout


class MetadataExtractor(BaseExtractor):

    # Internal helpers
    def _base_metadata(self, doc: fitz.Document) -> Dict[str, Any]:
        """
        Fields that are the same regardless of strategy.
        """
        meta: Dict[str, Any] = {"file_name": self.pdf_path.name}
        meta["page_count"] = doc.page_count

        try:
            meta["file_size_bytes"] = self.pdf_path.stat().st_size
        except Exception as e:
            self.add_warning(f"file size: {e}")
            meta["file_size_bytes"] = None

        try:
            meta["sha256"] = self._sha256()
        except Exception as e:
            self.add_error(f"sha256: {e}")
            meta["sha256"] = None

        return meta

    def _sha256(self) -> str:
        h, chunk = hashlib.sha256(), METADATA_CONFIG["hash_chunk_size"]
        with open(self.pdf_path, "rb") as fh:
            for block in iter(lambda: fh.read(chunk), b""):
                h.update(block)
        return h.hexdigest()

    def _pdf_native_fields(self, doc: fitz.Document) -> Dict[str, Any]:
        """
        Read native PDF metadata dict.
        """
        try:
            pdf_meta = doc.metadata or {}
        except Exception:
            pdf_meta = {}

        out: Dict[str, Any] = {}
        for field in METADATA_CONFIG["extract_fields"]:
            val = pdf_meta.get(field, "")
            out[field] = val.strip() if isinstance(val, str) and val.strip() else None

        # Normalise author key
        if "author" in out:
            out["authors"] = out.pop("author")

        return out

    def _is_valid(self, meta: Optional[Dict]) -> bool:
        """
        A result is considered valid if it has at least a non-trivial title.
        """
        if not meta:
            return False
        title = meta.get("title") or ""
        return bool(title and len(title.strip()) > 5)

    # Strategy methods
    def extract_pymupdf4llm(self, doc: fitz.Document) -> Optional[Dict[str, Any]]:
        """
        Primary title source: PyMuPDF4LLM GNN layout (boxclass='title').
        Remaining fields from PDF native metadata.
        """
        try:
            llm_data = document_layout(doc)
            first_page = (llm_data.get("pages") or [{}])[0]
            title = None

            for box in first_page.get("boxes", []):
                if box.get("boxclass") == "title":
                    text = " ".join(
                        span.get("text", "")
                        for line in (box.get("textlines") or [])
                        for span in (line.get("spans") or [])
                    ).strip()
                    if text and len(text) > 5:
                        title = text
                        break

            if not title:
                return None

            meta = self._base_metadata(doc)
            meta.update(self._pdf_native_fields(doc))
            meta["title"] = title
            meta["strategy"] = "pymupdf4llm"
            return meta

        except Exception as e:
            self.add_warning(f"pymupdf4llm metadata failed: {e}", "pymupdf4llm")
            return None

    def extract_heuristic(self, doc: fitz.Document) -> Optional[Dict[str, Any]]:
        """
        Heuristic: largest-font text in the top 30% of page 0 as title.
        """
        try:
            meta = self._base_metadata(doc)
            meta.update(self._pdf_native_fields(doc))

            # Try to override title with font-size heuristic
            title = self._heuristic_title(doc)
            if title:
                meta["title"] = title

            meta["strategy"] = "heuristic"

            # Return only if it endeds up with a usable title
            return meta if self._is_valid(meta) else None

        except Exception as e:
            self.add_warning(f"heuristic metadata failed: {e}", "heuristic")
            return None

    def extract_nemotron(self, doc: fitz.Document) -> Optional[Dict[str, Any]]:
        """
        Nemotron slot: falls back to raw PDF metadata title.
        """
        try:
            meta = self._base_metadata(doc)
            meta.update(self._pdf_native_fields(doc))
            meta["strategy"] = "nemotron"
            return meta if self._is_valid(meta) else None
        except Exception as e:
            self.add_warning(f"nemotron metadata failed: {e}", "nemotron")
            return None

    # Private helpers
    def _heuristic_title(self, doc: fitz.Document) -> Optional[str]:
        if doc.page_count == 0:
            return None
        page = doc[0]
        page_h = page.rect.height
        spans = []

        try:
            for block in page.get_text("dict").get("blocks", []):
                if block.get("type", 0) != 0:
                    continue
                for line in block.get("lines", []):
                    for sp in line.get("spans", []):
                        txt = sp.get("text", "").strip()
                        if txt:
                            spans.append({
                                "text": txt,
                                "size": sp.get("size", 0),
                                "y0": sp["bbox"][1],
                            })
        except Exception as e:
            self.add_warning(f"heuristic title span scan: {e}", "heuristic")
            return None

        if not spans:
            return None

        max_size = max(s["size"] for s in spans)
        candidates = [
            s for s in spans
            if s["size"] >= max_size * 0.85 and s["y0"] <= page_h * 0.30
        ]
        if not candidates:
            return None

        title = " ".join(c["text"] for c in candidates[:3])
        title = " ".join(title.split())
        return title if len(title) > 10 else None

    # Save helper
    def save(self, metadata: Dict[str, Any]) -> Path:
        out_dir = self.ensure_output_dir()
        out_path = out_dir / OUTPUT_CONFIG["metadata_filename"]
        with open(out_path, "w", encoding="utf-8") as fh:
            json.dump(metadata, fh, indent=2, ensure_ascii=False)
        self.output_path = out_path
        logging.info("Metadata saved -> %s", out_path)
        return out_path

