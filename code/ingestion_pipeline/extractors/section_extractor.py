"""
SectionExtractor

Output schema per section:
    {
        "title": str,
        "start_page": int,
        "end_page": int,
        "type": str,
        "confidence": str,
        "source": str
    }
"""

import fitz
import json
import pymupdf4llm
import re
import statistics

from pathlib import Path
from typing import Any, Dict, List, Optional

from ..config import OUTPUT_CONFIG, SECTION_CONFIG
from .base_extractor import BaseExtractor
from .layout import document_layout


class SectionExtractor(BaseExtractor):

    # Strategy methods
    def extract_pymupdf4llm(self, doc: fitz.Document) -> Optional[List[Dict[str, Any]]]:
        try:
            llm_data = document_layout(doc)
            cfg = SECTION_CONFIG["pymupdf4llm"]
            sec_classes = set(cfg["layout_section_classes"])
            def _is_real_section_header(text: str, boxclass: str) -> bool:
                if boxclass == "section-header":
                    return True
                if boxclass != "title":
                    return False
                if re.match(r"^\d+(?:\.\d+)*\.?\s+", text):
                    return True
                return bool(re.match(
                    r"^(Abstract|Introduction|Methods|Materials and Methods|Methodology|"
                    r"Results|Discussion|Conclusion|Conclusions|References|Bibliography|"
                    r"Acknowledgements|Appendix|Appendices)\b",
                    text, re.IGNORECASE,
                ))
            candidates: List[Dict] = []

            for page_data in llm_data.get("pages", []):
                pno = page_data["page_number"]
                for box in page_data.get("boxes", []):
                    boxclass = box.get("boxclass")
                    if boxclass not in sec_classes:
                        continue
                    text = " ".join(
                        span.get("text", "")
                        for line in (box.get("textlines") or [])
                        for span in (line.get("spans") or [])
                    ).strip()
                    if text and _is_real_section_header(text, boxclass):
                        candidates.append({
                            "title": text,
                            "start_page": pno,
                            "type": box.get("boxclass"),
                            "confidence": cfg["confidence"],
                            "source": "pymupdf4llm_layout",
                        })

            if not candidates:
                return None

            self._fill_end_pages(candidates, doc.page_count)
            return candidates

        except Exception as e:
            self.add_warning(f"pymupdf4llm sections: {e}", "pymupdf4llm")
            return None

    def extract_heuristic(self, doc: fitz.Document) -> Optional[List[Dict[str, Any]]]:
        try:
            cfg = SECTION_CONFIG["heuristic"]
            std_pat = re.compile(
                "|".join(f"({p})" for p in cfg["section_patterns"]),
                re.IGNORECASE,
            )
            num_pat = re.compile(r"^\d+(\.\d+)*\.?\s+")

            all_spans = self._collect_spans(doc)
            min_l, max_l = cfg["min_title_length"], cfg["max_title_length"]
            candidates, learned, seen = [], [], set()

            # Pass 1: standard patterns
            for sp in all_spans:
                if not (min_l <= len(sp["text"]) <= max_l):
                    continue
                if std_pat.match(sp["text"]) and (sp["is_bold"] or sp["is_italic"] or sp["is_larger"]):
                    sr = sp["size"] / sp["median_size"] if sp["median_size"] > 0 else 1.0
                    learned.append({**sp, "sr_min": sr * 0.95, "sr_max": sr * 1.05})
                    candidates.append({**sp, "type": "standard", "confidence": "high", "source": "standard_pattern"})
                    seen.add((sp["page"], sp["text"].lower()))

            # Deduplicate learned patterns
            seen_keys: set = set()
            unique_pats = []
            for p in learned:
                k = (p["is_bold"], p["is_italic"], p["is_all_caps"], p["is_title_case"], p["has_number_prefix"], p["font"])
                if k not in seen_keys:
                    seen_keys.add(k)
                    unique_pats.append(p)

            # Pass 2: learned patterns
            if cfg["enable_pattern_learning"]:
                for sp in all_spans:
                    if not (min_l <= len(sp["text"]) <= max_l):
                        continue
                    key = (sp["page"], sp["text"].lower())
                    if key in seen:
                        continue
                    sr = sp["size"] / sp["median_size"] if sp["median_size"] > 0 else 1.0
                    for pat in unique_pats:
                        if (
                                sp["is_bold"] == pat["is_bold"]
                                and sp["is_italic"] == pat["is_italic"]
                                and sp["is_all_caps"] == pat["is_all_caps"]
                                and sp["is_title_case"] == pat["is_title_case"]
                                and sp["has_number_prefix"] == pat["has_number_prefix"]
                                and pat["sr_min"] <= sr <= pat["sr_max"]
                                and sp["font"] == pat["font"]
                            ):
                            candidates.append({**sp, "type": "pattern_matched", "confidence": "high", "source": "learned_pattern"})
                            seen.add(key)
                            break

            # Pass 3: numbered sections
            for sp in all_spans:
                if not (min_l <= len(sp["text"]) <= max_l):
                    continue
                key = (sp["page"], sp["text"].lower())
                if key in seen:
                    continue
                if num_pat.match(sp["text"]) and (sp["is_bold"] or sp["is_italic"] or sp["is_larger"]):
                    candidates.append(
                        {
                            **sp,
                            "type": "numbered",
                            "confidence": "high" if sp["is_bold"] else "medium",
                            "source": "numbered_section"
                        }
                    )
                    seen.add(key)

            if not candidates:
                return None

            candidates.sort(key=lambda x: x["page"])
            sections = [{
                "title": c["text"],
                "start_page": c["page"],
                "type": c["type"],
                "confidence": c["confidence"],
                "source": c["source"],
            } for c in candidates]
            self._fill_end_pages(sections, doc.page_count)
            return sections

        except Exception as e:
            self.add_warning(f"heuristic sections: {e}", "heuristic")
            return None

    def extract_nemotron(self, doc: fitz.Document) -> Optional[List[Dict[str, Any]]]:
        """
        Nemotron does not detect sections - delegate to heuristic.
        """
        return self.extract_heuristic(doc)

    # Helpers
    def _collect_spans(self, doc: fitz.Document) -> List[Dict]:
        num_pat = re.compile(r"^\d+(\.\d+)*\.?\s+")
        all_spans = []
        for page in doc:
            pno = page.number + 1
            try:
                d = page.get_text("dict")
            except Exception:
                continue
            sizes = [
                sp.get("size", 0)
                for b in d.get("blocks", []) if b.get("type", 0) == 0
                for line in b.get("lines", [])
                for sp in line.get("spans", []) if sp.get("size", 0) > 0
            ]
            med = statistics.median(sizes) if sizes else 12.0
            cfg = SECTION_CONFIG["heuristic"]
            for b in d.get("blocks", []):
                if b.get("type", 0) != 0:
                    continue
                for line in b.get("lines", []):
                    for sp in line.get("spans", []):
                        txt = sp.get("text", "").strip()
                        if not txt:
                            continue
                        if txt.count("�") / max(len(txt), 1) > 0.05:
                            continue
                        if re.match(r"^(figure|fig\.?|table)\s+\d+", txt, re.IGNORECASE):
                            continue
                        sz = sp.get("size", 0)
                        fl = sp.get("flags", 0)
                        all_spans.append({
                            "text": txt,
                            "page": pno,
                            "size": sz,
                            "font": sp.get("font", ""),
                            "is_bold": bool(fl & 2**4),
                            "is_italic": bool(fl & 2**1),
                            "is_all_caps": txt.isupper(),
                            "is_title_case": txt.istitle(),
                            "has_number_prefix": bool(num_pat.match(txt)),
                            "median_size": med,
                            "is_larger": sz >= med * cfg["font_size_multiplier"],
                        })
        return all_spans

    @staticmethod
    def _fill_end_pages(candidates: List[Dict], total_pages: int):
        deduped: List[Dict] = []
        seen = set()
        for sec in candidates:
            title = re.sub(r"\s+", " ", str(sec.get("title") or "")).strip()
            key = (int(sec.get("start_page", 1)), title.casefold())
            if not title or key in seen:
                continue
            seen.add(key)
            sec["title"] = title
            deduped.append(sec)

        candidates[:] = sorted(deduped, key=lambda x: int(x.get("start_page", 1)))
        for i, sec in enumerate(candidates):
            start = max(1, min(total_pages, int(sec.get("start_page", 1))))
            next_start = int(candidates[i + 1].get("start_page", total_pages + 1)) if i + 1 < len(candidates) else total_pages + 1
            end = min(total_pages, max(start, next_start - 1))
            sec["start_page"] = start
            sec["end_page"] = end

    # Save
    def save(self, sections: List[Dict]) -> Path:
        out_dir = self.ensure_output_dir()
        out_path = out_dir / OUTPUT_CONFIG["sections_filename"]
        with open(out_path, "w", encoding="utf-8") as fh:
            json.dump(sections, fh, indent=2, ensure_ascii=False)
        self.output_path = out_path
        import logging
        logging.info("Sections saved -> %s (%d sections)", out_path, len(sections))
        return out_path

