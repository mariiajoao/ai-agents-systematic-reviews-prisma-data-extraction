"""
Nemotron integration

Provides model loading, page inference, and detection extraction.
"""

import logging
import os
import importlib
import numpy as np
import pymupdf as fitz
import sys

from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional

REPO_ROOT = Path(__file__).resolve().parents[2]
NEMOTRON_SRC = Path(os.environ.get("NEMOTRON_SOURCE_PATH", str(REPO_ROOT / "nemotron-page-elements-v3")))

for candidate in (REPO_ROOT, NEMOTRON_SRC):
    candidate_str = str(candidate)
    if candidate.exists() and candidate_str not in sys.path:
        sys.path.insert(0, candidate_str)

try:
    import torch
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    # Create a fallback context manager for when torch is unavailable
    from contextlib import contextmanager

    @contextmanager
    def inference_mode():
        yield

try:
    from PIL import Image
    PIL_AVAILABLE = True
except ImportError:
    PIL_AVAILABLE = False


class NemotronManager:
    """
    Manages Nemotron model loading and inference.
    """
    def __init__(self, render_dpi: int = 150, conf_overrides: Optional[Dict[str, float]] = None):
        """
        Initialize Nemotron manager.
        """
        self.render_dpi = render_dpi
        self.conf_overrides = conf_overrides or {}
        self.model = None
        self.page_errors = {}
        self._document_detections = {}
        self.load_error = None
        self.cuda_available = torch.cuda.is_available() if TORCH_AVAILABLE else False
        self.logger = logging.getLogger(__name__)

    def load_model(self) -> bool:
        """
        Load Nemotron v3 model.
        """
        if self.model is not None:
            return True
        if not TORCH_AVAILABLE:
            self.load_error = "PyTorch is unavailable"
            self.logger.error(
                "torch not available - Nemotron requires PyTorch. "
                "Install: pip install torch torchvision"
            )
            return False

        try:
            from nemotron_page_elements_v3.model import YoloXWrapper

            self.logger.info("Loading nemotron-page-elements-v3...")
            local_weights = Path(os.environ.get("NEMOTRON_WEIGHTS_PATH", str(NEMOTRON_SRC / "nemotron_page_elements_v3" / "weights.pth")))
            if local_weights.is_file() and local_weights.stat().st_size > 1_000_000:

                # The upstream factory downloads from main. Load the pinnedv local checkpoint directly for offline, repeatable inference.
                model_config = importlib.import_module("nemotron_page_elements_v3.page_element_v3").Exp()
                network = model_config.get_model()
                checkpoint = torch.load(str(local_weights), map_location="cpu", weights_only=False)
                network.load_state_dict(checkpoint["model"], strict=True)
                self.model = YoloXWrapper(network, model_config).eval().to(model_config.device)
            else:
                self.load_error = f"Local Nemotron weights unavailable at {local_weights}; run python -m ingestion_pipeline.setup_nemotron --install"
                self.logger.error(self.load_error)
                return False
            self.model.eval()
            self.load_error = None
            self.logger.info(f"Model loaded. Classes: {self.model.labels}")
            return True
        except Exception as e:
            self.load_error = str(e)
            self.logger.error(f"Failed to load Nemotron model: {e}")
            return False

    def infer_page(self, fitz_page: fitz.Page) -> List[Dict[str, Any]]:
        """
        Run inference on a single page.
        """
        if self.model is None:
            self.logger.warning("Model not loaded. Call load_model() first.")
            return []

        try:
            from nemotron_page_elements_v3.utils import postprocess_preds_page_element

            # Rasterize page
            img_arr = self._rasterize_page(fitz_page)
            if img_arr is None:
                return []

            h_px, w_px = img_arr.shape[:2]
            page_rect = fitz_page.rect
            w_pt = page_rect.width
            h_pt = page_rect.height

            # Inference
            if TORCH_AVAILABLE:
                ctx = torch.inference_mode()
            else:
                from contextlib import nullcontext
                ctx = nullcontext()

            with ctx:
                x = self.model.preprocess(img_arr)
                preds = self.model(x, img_arr.shape)[0]

            # Confidence overrides
            thresholds = self.model.thresholds_per_class.copy()
            thresholds.update(self.conf_overrides)

            # Postprocess
            boxes, labels, scores = postprocess_preds_page_element(
                preds, thresholds, self.model.labels
            )

            # Build detection list
            detections = []
            for box, label_idx, score in zip(boxes, labels, scores):
                x0n, y0n, x1n, y1n = box
                # pixels
                x0px, y0px = x0n * w_px, y0n * h_px
                x1px, y1px = x1n * w_px, y1n * h_px
                # points (PDF)
                x0pt, y0pt = x0n * w_pt, y0n * h_pt
                x1pt, y1pt = x1n * w_pt, y1n * h_pt

                label = self.model.labels[int(label_idx)]

                detections.append(
                    {
                        "bbox": [
                            float(x0n),
                            float(y0n),
                            float(x1n),
                            float(y1n),
                        ],  # normalised
                        "label": label,
                        "score": float(score),
                        "bbox_px": [x0px, y0px, x1px, y1px],
                        "bbox_pt": [x0pt, y0pt, x1pt, y1pt],
                    }
                )

            return detections

        except Exception as e:
            self.page_errors[fitz_page.number + 1] = str(e)
            self.logger.error(f"Inference failed on page {fitz_page.number + 1}: {e}")
            return []

    def infer_document(self, doc: fitz.Document) -> Dict[int, List[Dict[str, Any]]]:
        """
        Run inference on all pages of a document.
        """
        if self.model is None:
            self.logger.warning("Model not loaded.")
            return {}

        identity = (id(doc), doc.name, doc.page_count, self.render_dpi)
        if identity in self._document_detections:
            return self._document_detections[identity]
        page_detections = {}
        self.logger.info(f"Inferring {doc.page_count} page(s) with Nemotron v3...")

        for page in doc:
            pno = page.number + 1
            detections = self.infer_page(page)
            page_detections[pno] = detections

            # Log summary
            label_summary = defaultdict(int)
            for d in detections:
                label_summary[d["label"]] += 1
            self.logger.info(
                f"Page {pno:3d}: {len(detections):3d} detections -"
                f" {dict(label_summary)}"
            )

        self._document_detections[identity] = page_detections
        return page_detections

    def get_detections_by_label(
        self,
        page_detections: Dict[int, List[Dict]],
        label: str,
    ) -> List[Dict[str, Any]]:
        """
        Filter detections by label across all pages.
        """
        result = []
        for pno in sorted(page_detections.keys()):
            for det in page_detections[pno]:
                if det["label"] == label:
                    det["page"] = pno
                    result.append(det)
        return result

    def get_detections_in_label_set(
        self,
        page_detections: Dict[int, List[Dict]],
        label_set: set,
    ) -> List[Dict[str, Any]]:
        """
        Filter detections by label set (any label in the set).
        """
        result = []
        for pno in sorted(page_detections.keys()):
            for det in page_detections[pno]:
                if det["label"] in label_set:
                    det["page"] = pno
                    result.append(det)
        return result

    def _rasterize_page(self, fitz_page: fitz.Page, dpi: Optional[int] = None) -> Optional[np.ndarray]:
        """
        Convert a fitz page to numpy RGB array.
        """
        try:
            dpi = dpi or self.render_dpi
            mat = fitz.Matrix(dpi / 72, dpi / 72)
            pix = fitz_page.get_pixmap(matrix=mat, alpha=False)
            img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
            return np.array(img)
        except Exception as e:
            self.logger.error(f"Failed to rasterize page {fitz_page.number + 1}: {e}")
            return None

    def render_bbox(self, fitz_page: fitz.Page, bbox_pt: List[float], dpi: int = 150) -> Optional[Image.Image]:
        """
        Render a bbox region of a page as PIL Image.
        """
        try:
            rect = (
                fitz.Rect(*bbox_pt) if not isinstance(bbox_pt, fitz.Rect) else bbox_pt
            )
            clip = rect & fitz_page.rect
            if clip.is_empty or clip.width < 2 or clip.height < 2:
                return None
            mat = fitz.Matrix(dpi / 72, dpi / 72)
            pix = fitz_page.get_pixmap(matrix=mat, clip=clip, alpha=False)
            return Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
        except Exception as e:
            self.logger.error(f"Failed to render bbox: {e}")
            return None

