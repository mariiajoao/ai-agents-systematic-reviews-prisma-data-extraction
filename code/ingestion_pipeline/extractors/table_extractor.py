"""
TableExtractor

Output schema per table dict:
    {
        "page": int,
        "caption": str,
        "rows": int,
        "columns": int,
        "data": list[list[str]],
        "bbox": list[float] | None,
        "source": str,
        "confidence": float | None, # Nemotron only
    }
"""

import fitz
import json
import logging
import pymupdf4llm
import re

from pathlib import Path
from typing import Any, Dict, List, Optional

from ..config import OUTPUT_CONFIG, TABLE_CONFIG
from .base_extractor import BaseExtractor
from .layout import document_layout, table_regions


class TableExtractor(BaseExtractor):
    def __init__(self, pdf_path: Path | str, output_base: Path | str, nemotron_manager=None):
        super().__init__(pdf_path, output_base)
        self.nemotron_manager = nemotron_manager
        self._table_re = re.compile(TABLE_CONFIG["heuristic"]["table_pattern"])
        self._section_re = re.compile(r"^\d+(?:\.\d+)*\.?\s+[A-Z]")

    # Strategy methods
    def extract_pymupdf4llm(self, doc: fitz.Document) -> Optional[List[Dict[str, Any]]]:
        """
        GNN-classified 'table' boxes + fitz.find_tables() for accurate bbox.
        """
        tables: List[Dict] = []
        try:
            llm_data = document_layout(doc)
            table_cls = TABLE_CONFIG["pymupdf4llm"]["table_classes"]

            for page_data in llm_data.get("pages", []):
                pno = page_data["page_number"]
                page = doc[pno - 1]

                llm_tables = []
                for box in page_data.get("boxes", []):
                    if box.get("boxclass") not in table_cls:
                        continue
                    extract = (box.get("table") or {}).get("extract")
                    if not extract:
                        continue
                    llm_tables.append({
                        "data": extract,
                        "rows": len(extract),
                        "columns": len(extract[0]) if extract else 0,
                        "bbox": box.get("bbox"),
                    })

                if not llm_tables:
                    continue

                try:
                    finders = table_regions(page)
                    table_finders = getattr(finders, "tables", finders)
                    for finder in table_finders:
                        # Prefer the structure attached to this exact spatial region.
                        data = self._finder_data(finder)
                        if not data:
                            continue
                        lt = {"data": data, "rows": len(data), "columns": len(data[0]) if data else 0}
                        caption = self._nearest_caption(page, list(finder.bbox))
                        if not caption:
                            continue
                        tables.append({
                            "page": pno,
                            "caption": caption,
                            "rows": lt["rows"],
                            "columns": lt["columns"],
                            "data": lt["data"],
                            "bbox": list(finder.bbox),
                            "source": "pymupdf4llm",
                        })
                except Exception:
                    for lt in llm_tables:
                        caption = self._nearest_caption(page, None)
                        if not caption:
                            continue
                        tables.append({
                            "page": pno,
                            "caption": caption,
                            "rows": lt["rows"],
                            "columns": lt["columns"],
                            "data": lt["data"],
                            "bbox": None,
                            "source": "pymupdf4llm",
                        })

        except Exception as e:
            self.add_warning(f"pymupdf4llm tables: {e}", "pymupdf4llm")
            return None

        return self._annotate_tables(doc, tables) or None

    def extract_heuristic(self, doc: fitz.Document) -> Optional[List[Dict[str, Any]]]:
        """
        Find table structures with fitz.find_tables(); match to nearby captions.
        """
        tables: List[Dict] = []
        window = TABLE_CONFIG["heuristic"]["table_search_window"]

        for page in doc:
            pno = page.number + 1
            try:
                page_tables: List[Dict[str, Any]] = []

                # All caption candidates on this page
                all_caps = [
                    {"text": re.sub(r"\s+", " ", b[4].strip()), "bbox": list(b[:4])}
                    for b in page.get_text("blocks")
                    if b[4].strip() and self._table_re.match(re.sub(r"\s+", " ", b[4].strip()))
                ]

                try:
                    finders = table_regions(page)
                    table_finders = getattr(finders, "tables", finders)
                except Exception:
                    table_finders = []

                for finder in table_finders:
                    extract = self._finder_data(finder)

                    if not extract:
                        continue
                    tbbox = list(finder.bbox)
                    caption = self._closest_caption(tbbox, all_caps, window)

                    if not caption:
                        continue

                    page_tables.append({
                        "page": pno,
                        "caption": caption,
                        "rows": len(extract),
                        "columns": len(extract[0]) if extract else 0,
                        "data": extract,
                        "bbox": tbbox,
                        "source": "heuristic",
                    })

                if not page_tables:
                    page_tables = self._extract_textual_tables(page, all_caps)

                tables.extend(page_tables)
            except Exception as e:
                self.add_warning(f"heuristic tables page {pno}: {e}", "heuristic")

        return self._annotate_tables(doc, tables) or None

    def extract_nemotron(self, doc: fitz.Document) -> Optional[List[Dict[str, Any]]]:
        """
        Nemotron YOLOX table region detection + fitz structure extraction.
        """
        try:
            manager = self.nemotron_manager
            if manager is None:
                from .nemotron_integration import NemotronManager
                manager = NemotronManager(render_dpi=TABLE_CONFIG["nemotron"]["render_dpi"])
            if not manager.load_model():
                self.add_warning("Nemotron model unavailable", "nemotron")
                return None

            detections = manager.get_detections_in_label_set(
                manager.infer_document(doc),
                TABLE_CONFIG["nemotron"]["labels"],
            )

            tables: List[Dict] = []
            seen_regions = set()
            for det in detections:
                pno = det.get("page", 1)
                page = doc[pno - 1]
                try:
                    page_tables: List[Dict[str, Any]] = []
                    region = det.get("bbox_pt")
                    if not region:
                        continue
                    rect = fitz.Rect(region) & page.rect
                    key = (pno, *(round(v, 1) for v in rect))
                    if rect.is_empty or key in seen_regions:
                        continue
                    seen_regions.add(key)
                    finders = table_regions(page, clip=rect)
                    table_finders = getattr(finders, "tables", finders)
                    for finder in table_finders:
                        extract = self._finder_data(finder)
                        if not extract:
                            continue
                        tbbox = list(finder.bbox)
                        caption = self._nearest_caption(page, tbbox)
                        if not caption:
                            continue
                        page_tables.append({
                            "page": pno,
                            "caption": caption,
                            "rows": len(extract),
                            "columns": len(extract[0]) if extract else 0,
                            "data": extract,
                            "bbox": tbbox,
                            "confidence": float(det.get("score", 0)),
                            "source": "nemotron",
                        })
                    tables.extend(page_tables)
                except Exception as e:
                    self.add_warning(f"nemotron table page {pno}: {e}", "nemotron")

            return self._annotate_tables(doc, tables) or None

        except Exception as e:
            self.add_warning(f"nemotron tables: {e}", "nemotron")
            return None

    @staticmethod
    def _finder_data(finder):
        data = finder.extract()
        header = getattr(finder, "header", None)
        names = getattr(header, "names", None)
        if data and getattr(header, "external", False) and names:
            return [list(names)] + data
        return data

    def _annotate_tables(self, doc, tables):
        for table in tables:
            bbox = table.get("bbox")
            if not bbox or len(bbox) != 4:
                table["needs_vlm"] = True
                continue
            page = doc[int(table["page"]) - 1]
            notes = []
            for block in page.get_text("blocks"):
                text = str(block[4]).strip()
                horizontal = block[0] < bbox[2] and block[2] > bbox[0]
                below = bbox[3] <= block[1] <= bbox[3] + 90
                if horizontal and below and re.match(r"^(?:Notes?\s*[:.]|[*†‡]|[a-z]\s*[):])", text):
                    notes.append(text)
            table["notes"] = notes
            table["raw_source_text"] = page.get_text("text", clip=fitz.Rect(bbox)).strip()
            table.setdefault("header_rows", 1)
            first_row = (table.get("data") or [[]])[0]
            if any(cell is None or not str(cell).strip() for cell in first_row):
                table["headers_ambiguous"] = True
                table["needs_vlm"] = True
            table.setdefault("structure_verified", table.get("source") != "textual_fallback")
        return tables

    # Caption helpers
    def _nearest_caption(self, page: fitz.Page, bbox: Optional[List[float]]) -> str:
        """
        Closest caption block to bbox on the given page.
        """
        window = TABLE_CONFIG["heuristic"]["table_search_window"]
        all_caps = [
            {"text": re.sub(r"\s+", " ", b[4].strip()), "bbox": list(b[:4])}
            for b in page.get_text("blocks")
            if b[4].strip() and self._table_re.match(re.sub(r"\s+", " ", b[4].strip()))
        ]
        return self._closest_caption(bbox, all_caps, window) if bbox else (
            all_caps[0]["text"] if all_caps else ""
        )

    def _closest_caption(self, tbbox: List[float], caps: List[Dict], window: float) -> str:
        best, best_d = "", float("inf")
        for c in caps:
            d = self._vert_dist(tbbox, c["bbox"])
            if d < best_d and d <= window:
                best, best_d = c["text"], d
        return best

    def _extract_textual_tables(self, page: fitz.Page, captions: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Fallback for text-rendered tables that `find_tables()` misses.

        Uses the caption position as an anchor, then reconstructs rows from the
        words between the caption and the next section heading.
        """
        tables: List[Dict[str, Any]] = []
        if not captions:
            captions = [
                {"text": re.sub(r"\s+", " ", b[4].strip()), "bbox": list(b[:4])}
                for b in page.get_text("blocks")
                if b[4].strip() and self._table_re.match(re.sub(r"\s+", " ", b[4].strip()))
            ]

        if not captions:
            return tables

        page_blocks = page.get_text("blocks")
        words = page.get_text("words")

        for caption in captions:
            cap_bbox = caption.get("bbox") or [0, 0, 0, 0]
            cap_bottom = float(cap_bbox[3])
            next_heading_top = float(page.rect.height)
            middle = page.rect.width / 2
            # Caption wholly in one text column: do not absorb the adjacent column.
            left = float(page.rect.x0)
            right = float(page.rect.x1)
            if cap_bbox[2] < middle + 10:
                right = middle
            elif cap_bbox[0] > middle - 10:
                left = middle
            for other in captions:
                other_box = other.get("bbox") or []
                if len(other_box) == 4 and other_box[1] > cap_bottom and other_box[0] < right and other_box[2] > left:
                    next_heading_top = min(next_heading_top, float(other_box[1]))

            for block in page_blocks:
                text = re.sub(r"\s+", " ", str(block[4]).strip())
                if not text:
                    continue
                if block[1] <= cap_bottom:
                    continue
                if self._section_re.match(text):
                    if block[0] < right and block[2] > left:
                        next_heading_top = min(next_heading_top, float(block[1]))

            table_words = [
                {
                    "text": w[4],
                    "x0": float(w[0]),
                    "y0": float(w[1]),
                    "x1": float(w[2]),
                    "y1": float(w[3]),
                }
                for w in words
                if w[4].strip() and w[1] >= cap_bottom and w[3] <= next_heading_top and w[0] >= left and w[2] <= right
            ]

            if not table_words:
                continue

            rows = self._group_by_y(table_words)
            columns = self._infer_columns(rows)
            cells = [self._row_to_cells(row, columns) for row in rows]
            if len(cells) < 2 or len(columns) < 2:
                continue

            flat_text = "\n".join(" ".join(cell for cell in row if cell).strip() for row in cells).strip()
            tables.append(
                {
                    "page": int(page.number + 1),
                    "caption": caption.get("text", ""),
                    "rows": len(cells),
                    "columns": max((len(row) for row in cells), default=0),
                    "data": cells,
                    "text": flat_text,
                    "bbox": [min(w["x0"] for w in table_words), min(w["y0"] for w in table_words), max(w["x1"] for w in table_words), max(w["y1"] for w in table_words)],
                    "caption_bbox": cap_bbox,
                    "needs_vlm": True,
                    "structure_verified": False,
                    "source": "textual_fallback",
                }
            )

        return tables

    @staticmethod
    def _group_by_y(spans: List[Dict[str, Any]], y_threshold: Optional[float] = None) -> List[List[Dict[str, Any]]]:
        if not spans:
            return []
        if y_threshold is None:
            y_threshold = TABLE_CONFIG["heuristic"]["row_y_threshold"]

        spans = sorted(spans, key=lambda s: (s["y0"], s["x0"]))
        rows: List[List[Dict[str, Any]]] = []
        current: List[Dict[str, Any]] = [spans[0]]
        current_y = spans[0]["y0"]

        for span in spans[1:]:
            if abs(span["y0"] - current_y) <= y_threshold:
                current.append(span)
            else:
                rows.append(sorted(current, key=lambda s: s["x0"]))
                current = [span]
                current_y = span["y0"]

        if current:
            rows.append(sorted(current, key=lambda s: s["x0"]))

        return rows

    @staticmethod
    def _infer_columns(rows: List[List[Dict[str, Any]]], merge_tol: Optional[float] = None) -> List[float]:
        if not rows:
            return []
        if merge_tol is None:
            merge_tol = TABLE_CONFIG["heuristic"]["column_merge_tolerance"]

        xs = sorted(span["x0"] for row in rows for span in row)
        if not xs:
            return []

        clusters: List[List[float]] = []
        current = [xs[0]]
        for x in xs[1:]:
            if abs(x - current[-1]) <= merge_tol:
                current.append(x)
            else:
                clusters.append(current)
                current = [x]
        if current:
            clusters.append(current)

        return [sum(cluster) / len(cluster) for cluster in clusters]

    @staticmethod
    def _row_to_cells(row_spans: List[Dict[str, Any]], col_centers: List[float]) -> List[str]:
        if not col_centers:
            return [" ".join(span["text"] for span in row_spans).strip()]

        cells = [""] * len(col_centers)
        for span in row_spans:
            best = min(range(len(col_centers)), key=lambda i: abs(span["x0"] - col_centers[i]))
            cells[best] = (cells[best] + " " + span["text"]).strip()
        return cells

    @staticmethod
    def _vert_dist(a: List[float], b: List[float]) -> float:
        if a[3] < b[1]: return b[1] - a[3]
        if b[3] < a[1]: return a[1] - b[3]
        return 0.0

    # Save

    def save(self, tables: List[Dict[str, Any]], strategy_tag: str) -> List[Path]:
        """
        Persist tables to individual JSON files + index.json.
        strategy_tag is appended to each table_id for traceability.
        Returns list of written paths.
        """
        out_dir = self.ensure_output_dir(OUTPUT_CONFIG["subdir_names"]["tables"])
        written: List[Path] = []
        index: List[Dict] = []

        for i, t in enumerate(tables, 1):
            origin = t.get("source", strategy_tag)
            tid = f"table_{i:03d}_{origin}"
            t_out = dict(t)
            t_out["table_id"] = tid
            t_out["strategy"] = origin
            t_out.setdefault("notes", t.get("footnotes", []))

            fpath = out_dir / f"{tid}.json"
            try:
                with open(fpath, "w", encoding="utf-8") as fh:
                    json.dump(t_out, fh, indent=2, ensure_ascii=False)
                written.append(fpath)
            except Exception as e:
                self.add_warning(f"save table {tid}: {e}")

            index.append({
                "table_id": tid,
                "page": t.get("page"),
                "caption": t.get("caption", ""),
                "rows": t.get("rows", 0),
                "columns": t.get("columns", 0),
                "strategy": origin,
                "confidence": t.get("confidence"),
            })

        idx_path = out_dir / OUTPUT_CONFIG["tables_index_filename"]
        idx_path = out_dir / OUTPUT_CONFIG["tables_index_filename"]
        with open(idx_path, "w", encoding="utf-8") as fh:
            json.dump(index, fh, indent=2, ensure_ascii=False)

        origins = sorted({t.get("source", strategy_tag) for t in tables})
        logging.info("Tables saved -> %s (%d tables, strategies=%s)", out_dir, len(tables), origins)
        return written

