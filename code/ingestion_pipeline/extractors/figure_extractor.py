"""
FigureExtractor

Output schema per figure dict:
    {
        "page": int,
        "caption": str,
        "figure_number": str | None,
        "bbox": list[float] | None,
        "img_obj": PIL.Image | None,
        "confidence": float | None, # Nemotron only
        "source": str,
    }
"""

import fitz
import io
import json
import logging
import pymupdf4llm
import re

from pathlib import Path
from PIL import Image
from typing import Any, Dict, List, Optional

from ..config import FIGURE_CONFIG, OUTPUT_CONFIG
from .base_extractor import BaseExtractor
from .layout import document_layout


class FigureExtractor(BaseExtractor):
    def __init__(self, pdf_path: Path | str, output_base: Path | str, nemotron_manager=None):
        super().__init__(pdf_path, output_base)
        self.nemotron_manager = nemotron_manager
        self._cap_re = re.compile(FIGURE_CONFIG["heuristic"]["figure_pattern"], re.IGNORECASE)
        self._sub_re = re.compile(FIGURE_CONFIG["heuristic"]["subfigure_pattern"])

    # Strategy methods
    def extract_heuristic(self, doc: fitz.Document) -> Optional[List[Dict[str, Any]]]:
        """
        Caption-pattern detection + spatial image crop.
        """
        figures: List[Dict] = []

        for page in doc:
            pno = page.number + 1
            try:
                for block in page.get_text("blocks"):
                    x0, y0, x1, y1, text, *_ = block
                    text = text.strip().replace("\n", " ")
                    m = self._cap_re.match(text)
                    if not m:
                        continue

                    fig_no = m.group(2)
                    bbox = [x0, y0, x1, y1]
                    img = self._crop_near_caption(doc, page, bbox)

                    figures.append({
                        "page": pno,
                        "caption": text,
                        "figure_number": fig_no,
                        "bbox": list(fitz.Rect(bbox[0] - 10, max(0, bbox[1] - FIGURE_CONFIG["heuristic"]["figure_search_window"]), bbox[2] + 10, bbox[1]) & page.rect),
                        "caption_bbox": bbox,
                        "needs_vlm": True,
                        "img_obj": img,
                        "source": "heuristic",
                    })
            except Exception as e:
                self.add_warning(f"heuristic figures page {pno}: {e}", "heuristic")

        return figures or None

    def extract_nemotron(self, doc: fitz.Document) -> Optional[List[Dict[str, Any]]]:
        """
        YOLOX figure/chart region detection + caption from spatial proximity.
        """
        try:
            manager = self.nemotron_manager
            if manager is None:
                from .nemotron_integration import NemotronManager
                manager = NemotronManager(render_dpi=FIGURE_CONFIG["nemotron"]["render_dpi"])
            if not manager.load_model():
                self.add_warning("Nemotron model unavailable", "nemotron")
                return None

            detections = manager.get_detections_in_label_set(
                manager.infer_document(doc),
                FIGURE_CONFIG["nemotron"]["labels"],
            )

            figures: List[Dict] = []
            for det in detections:
                pno = det.get("page", 1)
                page = doc[pno - 1]
                bbox = det.get("bbox_pt")
                caption = self._nearest_caption(page, bbox) if bbox else ""
                fig_no = None
                if caption:
                    cm = self._cap_re.match(caption)
                    fig_no = cm.group(2) if cm else None

                img = self._render_bbox(page, bbox, FIGURE_CONFIG["nemotron"]["extract_dpi"]) if bbox else None

                figures.append({
                    "page": pno,
                    "caption": caption,
                    "figure_number": fig_no,
                    "bbox": [float(v) for v in bbox] if bbox else None,
                    "img_obj": img,
                    "confidence": float(det.get("score", 0)),
                    "source": "nemotron",
                })
            return figures or None

        except Exception as e:
            self.add_warning(f"nemotron figures: {e}", "nemotron")
            return None

    def extract_pymupdf4llm(self, doc: fitz.Document) -> Optional[List[Dict[str, Any]]]:
        """
        Picture/figure boxes from GNN layout analysis.
        """
        try:
            llm_data = document_layout(doc)
            pic_classes = FIGURE_CONFIG["pymupdf4llm"]["picture_classes"]
            figures: List[Dict] = []

            for page_data in llm_data.get("pages", []):
                pno = page_data.get("page_number", 1)
                page = doc[pno - 1]

                for box in page_data.get("boxes", []):
                    if box.get("boxclass") not in pic_classes:
                        continue
                    bbox = box.get("bbox")
                    caption = self._nearest_caption(page, bbox) if bbox else ""
                    fig_no = None
                    if caption:
                        cm = self._cap_re.match(caption)
                        fig_no = cm.group(2) if cm else None

                    img = self._render_bbox(page, bbox, 150) if bbox else self._first_page_image(doc, page)

                    figures.append({
                        "page": pno,
                        "caption": caption,
                        "figure_number": fig_no,
                        "bbox": [float(v) for v in bbox] if bbox else None,
                        "img_obj": img,
                        "source": "pymupdf4llm",
                    })

            return figures or None

        except Exception as e:
            self.add_warning(f"pymupdf4llm figures: {e}", "pymupdf4llm")
            return None

    # Image helpers
    def _render_bbox(self, page: fitz.Page, bbox: List[float], dpi: int) -> Optional[Image.Image]:
        try:
            rect = fitz.Rect(*bbox)
            clip = rect & page.rect
            if clip.is_empty or clip.width < 2 or clip.height < 2:
                return None
            mat = fitz.Matrix(dpi / 72, dpi / 72)
            pix = page.get_pixmap(matrix=mat, clip=clip, alpha=False)
            return Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
        except Exception:
            return None

    def _crop_near_caption(self, doc: fitz.Document, page: fitz.Page, cap_bbox: List[float]) -> Optional[Image.Image]:
        dpi = FIGURE_CONFIG["heuristic"]["composite_dpi"]
        window = FIGURE_CONFIG["heuristic"]["figure_search_window"]

        # Prefer the spatial region immediately above the caption.
        region = [cap_bbox[0] - 10, max(0, cap_bbox[1] - window), cap_bbox[2] + 10, cap_bbox[1]]
        rendered = self._render_bbox(page, region, dpi)
        if rendered is not None:
            return rendered

        # Fallback only if spatial rendering failed.
        for img_ref in page.get_images(full=True):
            try:
                data = doc.extract_image(img_ref[0])
                return Image.open(io.BytesIO(data["image"]))
            except Exception:
                continue
        return None

    def _first_page_image(self, doc: fitz.Document, page: fitz.Page) -> Optional[Image.Image]:
        for img_ref in page.get_images(full=True):
            try:
                data = doc.extract_image(img_ref[0])
                return Image.open(io.BytesIO(data["image"]))
            except Exception:
                continue
        return None

    def _nearest_caption(self, page: fitz.Page, bbox: Optional[List[float]]) -> str:
        window = FIGURE_CONFIG["heuristic"]["figure_search_window"]
        best, best_d = "", float("inf")
        for block in page.get_text("blocks"):
            x0, y0, x1, y1, text, *_ = block
            text = text.strip().replace("\n", " ")
            if not self._cap_re.match(text):
                continue
            d = self._vert_dist(bbox, [x0, y0, x1, y1]) if bbox else 0
            if d < best_d and d <= window:
                best, best_d = text, d
        return best

    @staticmethod
    def _vert_dist(a: List[float], b: List[float]) -> float:
        if a[3] < b[1]: return b[1] - a[3]
        if b[3] < a[1]: return a[1] - b[3]
        return 0.0

    # Save
    def save(self, figures: List[Dict[str, Any]], strategy_tag: str) -> List[Path]:
        out_dir = self.ensure_output_dir(OUTPUT_CONFIG["subdir_names"]["figures"])
        written: List[Path] = []
        index: List[Dict] = []

        for i, fig in enumerate(figures, 1):
            fig_no_clean = str(fig.get("figure_number") or "unk").replace(".", "_")
            fid = f"fig_{fig_no_clean}_{fig.get('source', strategy_tag)}_{i:03d}"

            # Save image
            img_obj = fig.get("img_obj")
            img_path = out_dir / f"{fid}.png"
            saved = False
            if img_obj:
                if img_obj.mode not in ("RGB", "RGBA", "L", "LA", "P"):
                    img_obj = img_obj.convert("RGB")
                try:
                    img_obj.save(str(img_path), "PNG")
                    written.append(img_path)
                    saved = True
                except Exception as e:
                    self.add_warning(f"save image {fid}: {e}")

            entry = {
                "figure_id": fid,
                "figure_number": fig.get("figure_number"),
                "page": fig.get("page"),
                "caption": fig.get("caption", ""),
                "bbox": fig.get("bbox"),
                "image_path": str(img_path.relative_to(self.output_base)) if saved else None,
                "strategy": fig.get("source", strategy_tag),
                "source": fig.get("source", strategy_tag),
                "confidence": fig.get("confidence"),
                "needs_vlm": bool(fig.get("needs_vlm", False)),
                "caption_bbox": fig.get("caption_bbox"),
            }
            index.append(entry)

        idx_path = out_dir / OUTPUT_CONFIG["figures_index_filename"]
        with open(idx_path, "w", encoding="utf-8") as fh:
            json.dump(index, fh, indent=2, ensure_ascii=False)

        origins = sorted({f.get("source", strategy_tag) for f in figures})
        logging.info("Figures saved -> %s (%d figs, strategies=%s)", out_dir, len(figures), origins)
        return written

