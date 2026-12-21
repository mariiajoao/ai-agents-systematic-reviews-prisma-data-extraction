"""
Chunker - produces indexable units from the ingestion pipeline output.
"""

import json
import logging
import re
import math
import tiktoken

from pathlib import Path
from typing import Any, Dict, List, Optional


logger = logging.getLogger(__name__)

# Sentence boundary: end of sentence followed by whitespace / end-of-string.
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")


class Chunker:
    def __init__(self, paper_output_dir: Path, chunking_config: dict, *, encoder_tokenizer=None, encoder_max_tokens=None):
        self.output_dir = Path(paper_output_dir)
        self.config = chunking_config
        self.paper_id = self.output_dir.name
        self.tokenizer = tiktoken.get_encoding(
            chunking_config.get("tokenizer", "cl100k_base")
        )
        self.encoder_tokenizer = encoder_tokenizer
        self.encoder_max_tokens = encoder_max_tokens
        self._section_map: Optional[Dict[int, List[str]]] = None
        self._section_records: Optional[List[Dict[str, Any]]] = None

    def chunk_all(self) -> List[Dict[str, Any]]:
        """
        Process all content types and return a flat list of chunks.
        Order: narrative text -> tables -> figures.
        """
        all_chunks: List[Dict[str, Any]] = []
        inventory = None
        manifest_path = self.output_dir / "manifest.json"
        if manifest_path.exists():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            inventory = manifest.get("pipeline", {}).get("artifact_inventory")

        # 1. Narrative text
        text_file = self.output_dir / "text.txt"
        if text_file.exists() and (inventory is None or "text.txt" in inventory):
            text_chunks = self._chunk_text(text_file)
            all_chunks.extend(text_chunks)
            logger.info("\t[text]    %d chunks", len(text_chunks))
        else:
            logger.warning("text.txt not found in %s - skipping.", self.output_dir)

        # 2. Tables
        tables_dir = self.output_dir / "tables"
        table_chunks: List[Dict[str, Any]] = []
        if tables_dir.exists():
            table_files = [self.output_dir / relative for relative in inventory if relative.startswith("tables/table_") and relative.endswith(".json")] if inventory is not None else list(tables_dir.glob("table_*.json"))
            for table_file in sorted(table_files):
                if table_file.name == "index.json":
                    continue
                table_chunks.extend(self._chunk_table(table_file))
        all_chunks.extend(table_chunks)
        logger.info("\t[tables]  %d chunks", len(table_chunks))

        # 3. Figures (with optional deduplication)
        figures_index = self.output_dir / "figures" / "index.json"
        fig_chunks: List[Dict[str, Any]] = []
        if figures_index.exists() and (inventory is None or "figures/index.json" in inventory):
            fig_chunks = self._chunk_figures(figures_index)
        all_chunks.extend(fig_chunks)
        logger.info("\t[figures] %d chunks", len(fig_chunks))

        return self._bounded_chunks(all_chunks)

    # Narrative text
    def _chunk_text(self, text_file: Path) -> List[Dict[str, Any]]:
        """
        Sentence-boundary-aware sliding window over text.txt.

        Strategy:
        1. Split the full text by '=== Page X ===' markers.
        2. For each page, split text into sentences.
        3. Greedily accumulate sentences until the chunk reaches *size* tokens.
        4. The overlap is applied as a sentence-level lookback rather than a
            raw token offset - this avoids chunks that start mid-sentence.
        """
        raw = text_file.read_text(encoding="utf-8")
        pages = self._split_by_pages(raw)
        section_map = self._get_section_map()

        size = self.config["text_chunk_size"]
        overlap = self.config["text_chunk_overlap"]

        chunks: List[Dict[str, Any]] = []
        chunk_index = 0

        for page_num, page_text in pages.items():
            page_text = page_text.strip()
            sentence_matches = list(re.finditer(r".*?(?:[.!?](?=\s+|$)|$)", page_text, flags=re.DOTALL))
            sentences_with_offsets = []
            for match in sentence_matches:
                text = match.group(0).strip()
                if not text:
                    continue
                leading = len(match.group(0)) - len(match.group(0).lstrip())
                start = match.start() + leading
                end = start + len(text)
                sentences_with_offsets.append((text, start, end))

            if not sentences_with_offsets:
                continue

            sentences = [x[0] for x in sentences_with_offsets]
            sent_offsets = [(x[1], x[2]) for x in sentences_with_offsets]

            # Encode all sentences once for efficiency.
            sent_tokens = [self.tokenizer.encode(s) for s in sentences]

            i = 0
            while i < len(sentences):
                # Count the actual source substring, including sentence separators.
                j = i + 1
                while j < len(sentences):
                    candidate = page_text[sent_offsets[i][0]:sent_offsets[j][1]]
                    if len(self.tokenizer.encode(candidate)) > size:
                        break
                    j += 1
                chunk_text = page_text[sent_offsets[i][0]:sent_offsets[j - 1][1]]
                chunk_id = f"{self.paper_id}_text_{chunk_index:04d}"

                chunk_start = sent_offsets[i][0]
                chunk_end = sent_offsets[j - 1][1]
                raw_sections = self._sections_for_span(page_num, page_text, chunk_start, chunk_end, section_map)
                section_str = " | ".join(raw_sections) if raw_sections else "unknown"

                chunks.append(
                    self._make_chunk(
                        chunk_id=chunk_id,
                        text=chunk_text,
                        content_type="narrative",
                        page=page_num,
                        section=section_str,
                        extra={
                            "chunk_index": chunk_index,
                            "source_file": "text.txt",
                        },
                    )
                )
                chunk_index += 1

                if j >= len(sentences):
                    break
                # Sentence-level overlap: step back until we have overlap tokens.
                overlap_tokens = 0
                step_back = j - 1
                while step_back >= i and overlap_tokens < overlap:
                    overlap_tokens += len(sent_tokens[step_back])
                    step_back -= 1
                # Next window starts at the sentence where overlap begins.
                i = j if overlap <= 0 else max(i + 1, step_back + 1)

        return chunks

    # Tables
    def _chunk_table(self, table_file: Path) -> List[Dict[str, Any]]:
        """Index tables as both full rows and precise property/entity/value pairs."""
        try:
            with open(table_file, encoding="utf-8") as fh:
                td = json.load(fh)
        except Exception as exc:
            logger.error("Failed to load %s: %s", table_file, exc)
            return []

        caption = str(td.get("caption", "")).strip()
        table_id = td.get("table_id", table_file.stem)
        page = td.get("page", 0)
        raw = [[self._clean_cell(c) for c in (row or [])] for row in (td.get("data") or [])]
        if not raw or len(raw) < 2:
            return []

        headers, rows = self._resolve_table_headers(raw, td.get("header_rows", 1))
        if not headers or not rows:
            return []

        header_line = " | ".join(headers)
        notes = td.get("notes", td.get("footnotes", []))
        notes_text = " | ".join(str(note) for note in notes) if isinstance(notes, list) else str(notes or "")
        transcription_suspect = any("[?]" in cell for row in raw for cell in row)
        needs_visual = bool(td.get("needs_vlm", False) or td.get("headers_ambiguous", False) or transcription_suspect)
        chunks: List[Dict[str, Any]] = []
        current_section = ""

        for row_idx, row in enumerate(rows):
            values = [str(c).strip() for c in (row or [])]
            if not any(values):
                continue
            if len(values) < len(headers):
                values += [""] * (len(headers) - len(values))

            row_label = values[0] or f"row_{row_idx}"
            data_values = values[1:]

            # A row that only has a first-column label and no data in any other column is a category divider inside the table body.
            if not any(v for v in data_values):
                current_section = row_label
                continue

            section_line = f"SECTION: {current_section}\n" if current_section else ""
            row_text = (
                f"TABLE: {caption}\nTABLE_ID: {table_id}\n"
                f"HEADERS: {header_line}\n{section_line}ROW: {row_label}\n"
                f"VALUES: {' | '.join(values)}\nNOTES: {notes_text}"
            )
            chunks.append(self._make_chunk(
                chunk_id=f"{self.paper_id}_table_{table_id}_row_{row_idx:03d}",
                text=row_text, content_type="tabular", page=page, section="table",
                extra={
                    "table_id": table_id, "table_row": row_label,
                    "table_row_index": row_idx, "table_headers": header_line,
                    "table_section": current_section or None,
                    "source_file": table_file.name, "sub_chunk": row_idx,
                    "total_sub_chunks": len(rows), "table_granularity": "row",
                    "needs_vlm": int(needs_visual), "table_notes": notes_text, "transcription_suspect": int(transcription_suspect),
                },
            ))

            # Generic table normalization: the first column is treated as the property/criterion label and every remaining column is an entity.
            # No concrete field or domain is encoded here.
            property_name = values[0]
            if len(headers) > 2:
                for col_idx in range(1, min(len(headers), len(values))):
                    entity = headers[col_idx]
                    value = values[col_idx]
                    if not entity or not value:
                        continue
                    pair_text = (
                        f"TABLE: {caption}\nTABLE_ID: {table_id}\n"
                        f"PROPERTY: {property_name}\nENTITY: {entity}\n"
                        f"{section_line}VALUE: {value}\nEXACT_ROW: {row_label} | {value}\nNOTES: {notes_text}"
                    )
                    chunks.append(self._make_chunk(
                        chunk_id=f"{self.paper_id}_table_{table_id}_r{row_idx:03d}_c{col_idx:03d}",
                        text=pair_text, content_type="tabular", page=page, section="table",
                        extra={
                            "table_id": table_id, "table_row": row_label,
                            "table_row_index": row_idx, "table_column": entity,
                            "table_column_index": col_idx, "table_headers": header_line,
                            "table_section": current_section or None,
                            "source_file": table_file.name, "sub_chunk": row_idx,
                            "table_granularity": "cell_pair",
                            "needs_vlm": int(needs_visual), "table_notes": notes_text, "transcription_suspect": int(transcription_suspect),
                        },
                    ))

        logger.debug("Table %s -> %d chunks.", table_id, len(chunks))
        return chunks

    @staticmethod
    def _clean_cell(cell: Any) -> str:
        """
        Mark unsupported control glyphs; do not guess their mathematical meaning.
        """
        text = str(cell) if cell is not None else ""
        text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]+", "[?]", text)
        return text.strip()

    @staticmethod
    def _resolve_table_headers(raw: List[List[str]], header_rows: int = 1) -> "tuple[List[str], List[List[str]]]":
        """
        Combine only explicitly identified header rows; never consume data by its vocabulary.
        """
        count = max(1, min(int(header_rows), len(raw)))
        width = max((len(row) for row in raw[:count]), default=0)
        labels = [[] for _ in range(width)]
        for row in raw[:count]:
            last = ""
            for index in range(width):
                cell = str(row[index]).strip() if index < len(row) else ""
                if cell:
                    last = cell
                label = cell or (last if count > 1 else "")
                if label and label not in labels[index]:
                    labels[index].append(label)
        return [" ".join(parts) or f"column_{index + 1}" for index, parts in enumerate(labels)], raw[count:]

    def _fits(self, text: str, limit: int) -> bool:
        if len(self.tokenizer.encode(text)) > limit:
            return False
        if self.encoder_tokenizer is not None and self.encoder_max_tokens:
            return len(self.encoder_tokenizer.encode(text, add_special_tokens=True, truncation=False)) <= int(self.encoder_max_tokens)
        return True

    def _fragments(self, text: str, limit: int, prefix: str = ""):
        offset = 0
        while offset < len(text):
            low, high = offset + 1, len(text)
            best = offset
            while low <= high:
                middle = (low + high) // 2
                if self._fits(prefix + text[offset:middle], limit):
                    best = middle
                    low = middle + 1
                else:
                    high = middle - 1
            if best == offset:
                raise ValueError("Chunk context exceeds configured token limits")
            if best < len(text):
                boundary = text.rfind(" ", offset + 1, best)
                if boundary > offset + (best-offset) // 2:
                    best = boundary
            yield prefix + text[offset:best], offset, best
            offset = best

    def _bounded_chunks(self, chunks):
        bounded = []
        for chunk in chunks:
            kind = chunk["metadata"].get("content_type")
            limit = int(self.config.get("table_max_tokens", 700) if kind == "tabular" else self.config.get("text_chunk_size", 500))
            if limit < 1:
                raise ValueError("Chunk token limits must be positive")
            if self._fits(chunk["text"], limit):
                bounded.append(chunk)
                continue
            # Preserve structural labels in metadata for every fragment.
            # Repeat a compact textual context only when it fits; never silently truncate.
            prefix = ""
            if kind == "tabular":
                candidate = "\n".join(line for line in chunk["text"].splitlines() if line.startswith(("TABLE:", "TABLE_ID:", "HEADERS:", "PROPERTY:", "ENTITY:", "SECTION:"))) + "\n"
                if self._fits(candidate, max(1, limit // 3)):
                    prefix = candidate
            for index, (text, start, end) in enumerate(self._fragments(chunk["text"], limit, prefix)):
                metadata = {**chunk["metadata"], "fragment_index": index, "parent_chunk_id": chunk["id"],
                            "fragment_start": start, "fragment_end": end, "num_tokens": len(self.tokenizer.encode(text)),
                            "char_count": len(text), "word_count": len(text.split())}
                bounded.append({"id": chunk["id"] + f"_part_{index:03d}", "text": text, "metadata": metadata})
        return bounded

    def _chunk_figures(self, figures_index: Path) -> List[Dict[str, Any]]:
        """
        Index figure captions with optional deduplication.
        """
        try:
            with open(figures_index, encoding="utf-8") as fh:
                index_data = json.load(fh)
        except Exception as exc:
            logger.error("Failed to load figures index: %s", exc)
            return []

        figures = (
            index_data
            if isinstance(index_data, list)
            else index_data.get("figures", [])
        )

        if self.config.get("dedup_figures", True):
            figures = self._dedup_figures(figures)

        chunks: List[Dict[str, Any]] = []
        for fig in figures:
            caption = fig.get("caption", "").strip()
            if not caption:
                continue

            fig_id = fig.get("figure_id") or fig.get("fig_id", "unknown")
            fig_number = fig.get("figure_number", "?")
            page = fig.get("page", 0)
            source = fig.get("source", fig.get("strategy", "unknown"))
            confidence = fig.get("confidence", None)

            extra: Dict[str, Any] = {
                "fig_id": fig_id,
                "figure_number": fig_number,
                "source_file": "figures/index.json",
                "detector": source,
            }
            if confidence is not None:
                extra["confidence"] = round(float(confidence), 4)

            chunks.append(
                self._make_chunk(
                    chunk_id=f"{self.paper_id}_fig_{fig_id}",
                    text=f"FIGURE {fig_number}: {caption}",
                    content_type="figure_caption",
                    page=page,
                    section="figure",
                    extra=extra,
                )
            )

        return chunks

    @staticmethod
    def _safe_float(value: Any, default: float = 0.0) -> float:
        try:
            if value is None or isinstance(value, bool):
                return default
            result = float(value)
            return result if math.isfinite(result) else default
        except (TypeError, ValueError, OverflowError):
            return default

    @staticmethod
    def _dedup_figures(figures: List[Dict]) -> List[Dict]:
        """
        Keep one detection per figure_number (highest confidence, nemotron preferred).
        """
        best: Dict[str, Dict] = {}
        for fig in figures:
            num = (fig.get("page"), fig.get("figure_number"), tuple(fig.get("bbox") or ()))
            if not fig.get("figure_number") or not fig.get("bbox"):
                num = (fig.get("figure_id", fig.get("fig_id")), len(best))
            conf = Chunker._safe_float(fig.get("confidence"))
            src = fig.get("source", fig.get("strategy", ""))
            if num not in best:
                best[num] = fig
            else:
                prev_conf = Chunker._safe_float(best[num].get("confidence"))
                prev_src = best[num].get("source", best[num].get("strategy", ""))
                if conf > prev_conf or (
                    conf == prev_conf
                    and src == "nemotron"
                    and prev_src != "nemotron"
                ):
                    best[num] = fig
        return list(best.values())

    # Shared helper
    def _make_chunk(self, chunk_id: str, text: str, content_type: str, page: int, section: str, extra: Dict[str, Any]) -> Dict[str, Any]:
        tokens = self.tokenizer.encode(text)
        metadata: Dict[str, Any] = {
            "paper_id": self.paper_id,
            "content_type": content_type,
            "page": page,
            "section": section,
            "num_tokens": len(tokens),
            "char_count": len(text),
            "word_count": len(text.split()),
        }
        metadata.update(extra)
        return {"id": chunk_id, "text": text, "metadata": metadata}

    # Utilities
    def _split_by_pages(self, raw: str) -> Dict[int, str]:
        pattern = re.compile(r"=== Page (\d+) ===")
        parts = pattern.split(raw)
        pages: Dict[int, str] = {}
        i = 1
        while i < len(parts) - 1:
            page_num = int(parts[i])
            page_text = parts[i + 1].strip()
            if page_text:
                pages[page_num] = page_text
            i += 2
        if not pages:
            logger.warning("No page markers in text.txt - treating entire file as page 1.")
            pages[1] = raw.strip()
        return pages

    def _get_section_map(self) -> Dict[int, List[str]]:
        if self._section_map is not None:
            return self._section_map

        sections_file = self.output_dir / "sections.json"
        if not sections_file.exists():
            self._section_records = []
            self._section_map = {}
            return self._section_map

        try:
            with open(sections_file, encoding="utf-8") as fh:
                data = json.load(fh)
        except Exception:
            self._section_records = []
            self._section_map = {}
            return self._section_map

        sections = data if isinstance(data, list) else data.get("sections", data.get("section", []))
        self._section_records = [
            sec for sec in sections
            if isinstance(sec, dict) and str(sec.get("title") or "").strip()
        ]
        section_map: Dict[int, List[str]] = {}
        for sec in self._section_records:
            title = str(sec.get("title", "unknown")).strip()
            try:
                start = int(sec.get("start_page", 0))
                end = int(sec.get("end_page", start))
            except (TypeError, ValueError):
                continue
            if start <= 0:
                continue
            for pg in range(start, max(start, end) + 1):
                section_map.setdefault(pg, []).append(title)

        self._section_map = section_map
        return self._section_map

    def _sections_for_span(self, page_num: int, page_text: str, start: int, end: int, page_fallback: Dict[int, List[str]]) -> List[str]:
        """
        Resolve section labels using heading positions on the current page.
        """
        records = self._section_records or []
        candidates = []
        for sec in records:
            try:
                sp = int(sec.get("start_page", 0))
                ep = int(sec.get("end_page", sp))
            except (TypeError, ValueError):
                continue
            if sp <= page_num <= ep:
                title = str(sec.get("title", "")).strip()
                if title:
                    candidates.append((sp, title))

        folded = page_text.casefold()
        positions = []
        for sp, title in sorted(candidates, key=lambda x: len(x[1]), reverse=True):
            needle = re.sub(r"\s+", " ", title).strip().casefold()
            if not needle:
                continue
            pos = folded.find(needle)
            if pos >= 0:
                positions.append((pos, pos + len(needle), title, sp))

        if positions:
            positions.sort(key=lambda x: (x[0], -len(x[2])))
            selected: List[str] = []
            for pos, _, title, _ in positions:
                next_positions = [p[0] for p in positions if p[0] > pos]
                section_end = min(next_positions) if next_positions else len(page_text)
                if end > pos and start < section_end and title not in selected:
                    selected.append(title)
            if selected:
                return selected

        prior = [(sp, title) for sp, title in candidates if sp <= page_num]
        if prior:
            latest_page = max(sp for sp, _ in prior)
            latest = [title for sp, title in prior if sp == latest_page]
            if latest:
                return latest
        return page_fallback.get(page_num, [])

