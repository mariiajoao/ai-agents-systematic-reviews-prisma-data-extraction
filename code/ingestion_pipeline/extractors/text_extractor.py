"""
TextExtractor
"""

import fitz
import json
import pymupdf4llm
import re

from pathlib import Path
from typing import List, Optional

from ..config import FIGURE_CONFIG, OUTPUT_CONFIG, TABLE_CONFIG, TEXT_CONFIG
from .base_extractor import BaseExtractor
from .layout import document_layout

try:
    import pytesseract
    from PIL import Image
    TESSERACT_AVAILABLE = True
except ImportError:
    TESSERACT_AVAILABLE = False


class TextExtractor(BaseExtractor):

    # Strategy methods
    def extract_pymupdf4llm(self, doc: fitz.Document) -> Optional[str]:
        """
        ML-based layout extraction.
        Tables/figures are replaced with textual references.
        OCR fallback per page if no text found.
        """
        try:
            llm_data = document_layout(doc)
        except Exception as e:
            self.add_warning(f"pymupdf4llm to_json: {e}", "pymupdf4llm")
            return None

        skip_classes = {"page-header", "page-footer"}
        table_classes = {"table"}
        figure_classes = {"picture", "figure"}
        caption_class = "caption"

        cap_pattern = re.compile(
            TABLE_CONFIG["heuristic"]["table_pattern"] + "|" +
            FIGURE_CONFIG["heuristic"]["figure_pattern"],
            re.IGNORECASE,
        )

        def _box_text(box):
            return " ".join(
                span.get("text", "")
                for line in (box.get("textlines") or [])
                for span in (line.get("spans") or [])
            ).strip()

        pages_text: List[str] = []

        pages_data = {int(page.get("page_number", 1)): page for page in llm_data.get("pages", [])}
        self.page_quality = {}
        for pno in range(1, doc.page_count + 1):
            page_data = pages_data.get(pno, {})
            boxes = page_data.get("boxes", [])

            # Collect valid captions
            captions = [
                {"index": i, "text": _box_text(b)}
                for i, b in enumerate(boxes)
                if b.get("boxclass") == caption_class
                    and cap_pattern.match(_box_text(b))
            ]

            def _nearest_caption(idx: int, kind: str) -> Optional[str]:
                best, best_d = None, float("inf")
                for c in captions:
                    t = c["text"].lower()
                    if kind == "table" and not t.startswith(("table", "tabela")):
                        continue
                    if kind == "figure" and not t.startswith(("figure", "figura", "fig.")):
                        continue
                    d = abs(c["index"] - idx)
                    if d < best_d:
                        best, best_d = c["text"], d
                return best

            parts: List[str] = []
            for i, box in enumerate(boxes):
                bc = box.get("boxclass", "")
                if bc in skip_classes:
                    continue
                if bc in table_classes:
                    cap = _nearest_caption(i, "table")
                    if cap:
                        parts.append(f"There is a table here - caption: {cap}")
                    continue
                if bc in figure_classes:
                    cap = _nearest_caption(i, "figure")
                    if cap:
                        parts.append(f"There is a figure here - caption: {cap}")
                    continue
                if bc == caption_class:
                    continue
                for tl in box.get("textlines", []):
                    line = "".join(sp.get("text", "") for sp in (tl.get("spans") or [])).strip()
                    if line:
                        parts.append(line)

            page_text = "\n".join(parts)

            # A surviving caption/placeholder must not conceal a missing body.
            meaningful = re.sub(r"There is a (?:table|figure) here[^\n]*", "", page_text).strip()
            native = doc[pno - 1].get_text("text", sort=True).strip()
            recovered = "layout"
            if native and (len(meaningful) < 50 or len(meaningful) < 0.35 * len(native)):
                page_text = self._clean(native)
                meaningful = page_text
                recovered = "native_page_recovery"
            # OCR fallback
            if not meaningful and TESSERACT_AVAILABLE:
                try:
                    page_text = self._ocr_page(doc[pno - 1])
                    recovered = "ocr_page_recovery"
                except Exception:
                    page_text = ""

            self.page_quality[pno] = {"source": recovered, "characters": len(page_text.strip()), "has_text": bool(page_text.strip())}
            if page_text.strip():
                pages_text.append(self._page_block(pno, page_text))

        return "\n\n".join(pages_text) if pages_text else None

    def extract_heuristic(self, doc: fitz.Document) -> Optional[str]:
        """
        Plain PyMuPDF text extraction with cleaning.
        """
        pages_text: List[str] = []
        for page in doc:
            pno = page.number + 1
            text = self._clean(page.get_text())
            if text.strip():
                pages_text.append(self._page_block(pno, text))
        return "\n\n".join(pages_text) if pages_text else None

    def extract_nemotron(self, doc: fitz.Document) -> Optional[str]:
        """
        Nemotron-assisted: use Nemotron bbox detections to clip page text, then fall back to heuristic per page.
        """
        try:
            from .nemotron_integration import NemotronManager
            manager = NemotronManager(render_dpi=150)
            if not manager.load_model():
                self.add_warning("Nemotron model unavailable; falling back to heuristic", "nemotron")
                return self.extract_heuristic(doc)

            page_detections = manager.infer_document(doc)
            pages_text: List[str] = []

            for page in doc:
                pno = page.number + 1
                detections = page_detections.get(pno, [])
                parts: List[str] = []

                for det in detections:
                    bbox_pt = det.get("bbox_pt")
                    if not bbox_pt:
                        continue
                    try:
                        t = page.get_text("text", clip=fitz.Rect(*bbox_pt)).strip()
                        if t:
                            parts.append(t)
                    except Exception:
                        continue

                page_text = self._clean("\n".join(parts)) if parts else self._clean(page.get_text())
                if page_text.strip():
                    pages_text.append(self._page_block(pno, page_text))

            return "\n\n".join(pages_text) if pages_text else None

        except Exception as e:
            self.add_warning(f"nemotron text: {e}", "nemotron")
            return None

    # Helpers
    def _page_block(self, pno: int, text: str) -> str:
        cfg = TEXT_CONFIG["heuristic"]
        if cfg.get("add_page_markers"):
            marker = cfg["page_marker_format"].format(page=pno)
            return f"\n{marker}\n{text.strip()}"
        return text.strip()

    def _clean(self, text: str) -> str:
        cfg = TEXT_CONFIG["heuristic"]
        if cfg.get("remove_line_break_hyphens"):
            text = re.sub(r"-\s*\n\s*", "", text)
        max_nl = cfg.get("max_consecutive_newlines", 2)
        text = re.sub(r"\n{" + str(max_nl + 1) + r",}", "\n" * max_nl, text)
        max_sp = cfg.get("max_consecutive_spaces", 1)
        text = re.sub(r" {" + str(max_sp + 1) + r",}", " " * max_sp, text)

        # PDF/layout extractors occasionally emit the same line twice when overlapping boxes or detector outputs cover one text region.
        # Remove only immediately repeated normalized lines; this is deliberately conservative so genuine repeated statements elsewhere are preserved.
        lines = text.splitlines()
        cleaned_lines = []
        previous_key = None
        for line in lines:
            stripped = line.strip()
            key = re.sub(r"\s+", " ", stripped).casefold()
            if stripped and key == previous_key:
                continue
            cleaned_lines.append(line)
            if stripped:
                previous_key = key
        text = "\n".join(cleaned_lines)
        return text.strip()

    def _ocr_page(self, page: fitz.Page, dpi: int = 300) -> str:
        if not TESSERACT_AVAILABLE:
            raise RuntimeError("Tesseract not available")
        pix = page.get_pixmap(matrix=fitz.Matrix(dpi / 72, dpi / 72))
        img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
        return pytesseract.image_to_string(img, lang=TEXT_CONFIG["heuristic"]["ocr_language"])

    # Save
    def save(self, text: str) -> Path:
        import logging
        out_dir = self.ensure_output_dir()
        out_path = out_dir / OUTPUT_CONFIG["text_filename"]
        with open(out_path, "w", encoding="utf-8") as fh:
            fh.write(text)
        self.output_path = out_path
        logging.info("Text saved -> %s (%d chars)", out_path, len(text))
        return out_path

