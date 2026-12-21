"""
PDF Ingestion Pipeline

Orchestrates the 5 extraction tasks with the 2 distinct routing modes:

Fallback chain (metadata, text, sections)
    1st -> 2nd -> 3rd
    The first strategy that returns a non-empty result wins;
    the others are not executed.

Multi-collect (tables, figures)
    All 3 strategies are executed.
    The 1st strategy's results are authoritative.
    2nd and 3rd results are merged in only when they contribute with
    items whose captions differ enough from every already-accepted item.
    Priority: 1st > 2nd > 3rd (no duplicates).
"""

import argparse
import hashlib
import datetime
import shutil
import tempfile
import uuid
import sys
import fitz
import json
import logging
import os
import time
import re

from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from .contracts import ingestion_fingerprint, artifact_inventory, verify_artifact_inventory, atomic_json, artifact_lock, file_sha256

from .config import (
    DEDUP_CONFIG,
    LOGGING_CONFIG,
    OUTPUT_CONFIG,
    PIPELINE_CONFIG,
    STRATEGY_ENABLED,
    STRATEGY_ROUTING,
)
from .extractors.figure_extractor import FigureExtractor
from .extractors.metadata_extractor import MetadataExtractor
from .extractors.section_extractor import SectionExtractor
from .extractors.table_extractor import TableExtractor
from .extractors.text_extractor import TextExtractor

try:
    from .extractors.nemotron_integration import NemotronManager
except Exception:
    NemotronManager = None


def _elapsed_seconds(start: float) -> float:
    return round(time.perf_counter() - start, 3)


def _record_timing(timings: Dict[str, Any], name: str, start: float, *, status: str = "completed", extra: Optional[Dict[str, Any]] = None) -> None:
    entry = {**timings.get(name, {}), "seconds": _elapsed_seconds(start), "status": status}
    if extra:
        entry.update(extra)
    timings[name] = entry


def _save_timing_file(path: Optional[Path], payload: Dict[str, Any]) -> None:
    if not path:
        return
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    except Exception as exc:
        logging.warning("Could not save timing file %s: %s", path, exc)


# Logging setup
def setup_logging(log_path: Path):
    logger = logging.getLogger()
    for handler in logger.handlers[:]:
        handler.close()
        logger.removeHandler(handler)
    level = getattr(logging, LOGGING_CONFIG["level"])
    logger.setLevel(level)

    fh = logging.FileHandler(log_path, encoding=LOGGING_CONFIG["file_encoding"])
    fh.setFormatter(logging.Formatter(LOGGING_CONFIG["format"]))
    fh.setLevel(level)

    ch = logging.StreamHandler()
    ch.setFormatter(logging.Formatter(LOGGING_CONFIG["console_format"]))
    ch.setLevel(level)

    logger.addHandler(fh)
    logger.addHandler(ch)


# Caption deduplication helpers
def _caption_tokens(caption: str) -> set:
    stop = DEDUP_CONFIG["caption_stopwords"]
    tokens = re.sub(r"[\W_]+", " ", caption.lower()).split()
    return {t for t in tokens if t not in stop and not t.isdigit()}


def _jaccard(a: str, b: str) -> float:
    ta, tb = _caption_tokens(a), _caption_tokens(b)
    if not ta or not tb:
        return 0.0
    inter = ta & tb
    return len(inter) / len(ta | tb)


def _is_duplicate(caption: str, accepted: List[Dict], threshold: float) -> bool:
    """
    Return True if caption is similar enough to any already-accepted item.
    """
    for item in accepted:
        if _jaccard(caption, item.get("caption", "")) >= threshold:
            return True
    return False


def _items_duplicate(candidate: Dict, accepted: List[Dict], threshold: float) -> bool:
    """A caption is a hint, not the identity of a physical document element."""
    for old in accepted:
        if old.get('page') != candidate.get('page'):
            continue
        a, b = candidate.get('bbox'), old.get('bbox')
        if not a or not b or len(a) != 4 or len(b) != 4:
            # Without geometry only exact content and an explicit identity suffice.
            identity = candidate.get('figure_number') or candidate.get('table_number')
            if identity is not None and identity == (old.get('figure_number') or old.get('table_number')) and candidate.get('data') == old.get('data') and candidate.get('caption') == old.get('caption'):
                return True
            continue
        intersection = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
        area_a = max(0, a[2]-a[0]) * max(0, a[3]-a[1])
        area_b = max(0, b[2]-b[0]) * max(0, b[3]-b[1])
        overlap = intersection / max(1e-9, area_a + area_b - intersection)
        if overlap >= 0.5 and (_jaccard(str(candidate.get('caption','')), str(old.get('caption',''))) >= threshold or not candidate.get('caption') and not old.get('caption')):
            return True
    return False


# Strategy dispatcher
def _get_method(extractor, strategy: str) -> Optional[Callable]:
    """
    Return the extractor method for the given strategy name, or None.
    """
    method_name = f"extract_{strategy}"
    return getattr(extractor, method_name, None)


def _strategy_enabled(strategy: Optional[str]) -> bool:
    if not strategy:
        return False
    return STRATEGY_ENABLED.get(strategy, False)


# Fallback chain (metadata / text / sections)
def run_fallback_chain(task: str, extractor, doc: fitz.Document, timings: Optional[Dict[str, Any]] = None) -> Tuple[Any, Optional[str]]:
    """
    Try 1st -> 2nd -> 3rd.
    Returns (result, strategy_name) for the first non-empty result, or (None, None) if all fail.
    """
    routing = STRATEGY_ROUTING[task]
    for slot in ("primary", "secondary", "tertiary"):
        strategy = routing.get(slot)
        if not _strategy_enabled(strategy):
            logging.info("\t[%s] %s=%s -> disabled, skipping", task, slot, strategy)
            continue

        method = _get_method(extractor, strategy)
        if method is None:
            logging.warning("\t[%s] %s=%s -> method not found", task, slot, strategy)
            continue

        logging.info("\t[%s] trying %s (%s)...", task, strategy, slot)
        _strategy_timer = time.perf_counter()
        try:
            result = method(doc)
        except Exception as e:
            extractor.add_error(f"{strategy} raised: {e}", strategy)
            extractor.log_strategy(strategy, executed=True, success=False, error=str(e))
            if timings is not None:
                timings.setdefault(task, {}).setdefault("strategies", {})[strategy] = {"seconds": _elapsed_seconds(_strategy_timer), "status": "failed"}
            continue

        if timings is not None:
            timings.setdefault(task, {}).setdefault("strategies", {})[strategy] = {"seconds": _elapsed_seconds(_strategy_timer), "status": "completed", "non_empty": bool(result)}

        extractor.log_strategy(strategy, executed=True, success=bool(result),
                                result=f"count={len(result)}" if isinstance(result, list) else "ok")

        if result and task == "text":
            pages = {int(value) for value in re.findall(r"=== Page (\d+) ===", str(result))}
            expected = {page.number + 1 for page in doc if page.get_text().strip() or page.get_images()}
            missing = expected - pages
            if missing:
                extractor.add_warning(f"Incomplete text coverage: missing pages {sorted(missing)}", strategy)
                continue
        if result:
            logging.info("\t[%s] %s succeeded", task, strategy)
            return result, strategy

        logging.info("\t[%s] %s returned empty, trying next", task, strategy)

    logging.warning("\t[%s] all strategies exhausted - no result", task)
    return None, None


# Multi-collect (tables / figures)
def run_multi_collect(task: str, extractor, doc: fitz.Document, timings: Optional[Dict[str, Any]] = None) -> Tuple[List[Dict], Dict[str, int]]:
    """
    Run all 3 strategies.
    Merge results: 1st is authoritative; 2nd/3rd items are added only if their caption is not a duplicate of any accepted item.

    Returns:
        merged_items - deduplicated list of dicts
        strategy_counts - {"primary": n, "secondary": n, "tertiary": n}
    """
    routing = STRATEGY_ROUTING[task]
    threshold = DEDUP_CONFIG["caption_similarity_threshold"]

    accepted: List[Dict] = []
    counts: Dict[str, int] = {}
    strategy_results: Dict[str, Optional[List[Dict]]] = {}

    # Step 1: collect from all strategies
    for slot in ("primary", "secondary", "tertiary"):
        strategy = routing.get(slot)
        if not _strategy_enabled(strategy):
            logging.info("\t[%s] %s=%s -> disabled", task, slot, strategy)
            strategy_results[slot] = None
            counts[slot] = 0
            continue

        method = _get_method(extractor, strategy)
        if method is None:
            logging.warning("\t[%s] %s=%s -> method not found", task, slot, strategy)
            strategy_results[slot] = None
            counts[slot] = 0
            continue

        logging.info("\t[%s] running %s (%s)...", task, strategy, slot)
        _strategy_timer = time.perf_counter()
        try:
            result = method(doc)
        except Exception as e:
            extractor.add_error(f"{strategy} raised: {e}", strategy)
            extractor.log_strategy(strategy, executed=True, success=False, error=str(e))
            if timings is not None:
                timings.setdefault(task, {}).setdefault("strategies", {})[strategy] = {"seconds": _elapsed_seconds(_strategy_timer), "status": "failed"}
            strategy_results[slot] = None
            counts[slot] = 0
            continue

        n = len(result) if result else 0
        if timings is not None:
            timings.setdefault(task, {}).setdefault("strategies", {})[strategy] = {"seconds": _elapsed_seconds(_strategy_timer), "status": "completed", "items": n}
        extractor.log_strategy(strategy, executed=True, success=bool(result), result=f"count={n}")
        strategy_results[slot] = result or []
        counts[slot] = n
        logging.info("\t[%s] %s -> %d item(s)", task, strategy, n)

    # Step 2: merge in priority order
    for slot in ("primary", "secondary", "tertiary"):
        items = strategy_results.get(slot) or []
        strategy = routing.get(slot, "")
        added = 0

        for item in items:
            cap = str(item.get("caption") or "").strip()
            if not cap:
                item = {**item, "needs_vlm": True}
            if not _items_duplicate(item, accepted, threshold):
                # Tag with the slot that contributed this item
                item = dict(item)
                item["merge_slot"] = slot
                accepted.append(item)
                added += 1
            else:
                logging.debug(
                    "\t[%s] dedup: '%s' (from %s) already covered", task, cap[:60], strategy
                )

        if slot != "primary":
            logging.info(
                "\t[%s] %s (%s) contributed %d new unique item(s)",
                task, strategy, slot, added,
            )

    total_primary = counts.get("primary", 0)
    logging.info(
        "\t[%s] merge complete - primary=%d, final accepted=%d",
        task, total_primary, len(accepted),
    )
    return accepted, counts


# Main pipeline
def _run_generation(pdf_path_str: str, output_dir: Optional[str] = None, timings_output: Optional[str] = None) -> Dict[str, Any]:
    """
    Full ingestion pipeline for a single PDF.
    Returns the manifest dict.
    """
    pdf_path = Path(pdf_path_str)
    if not pdf_path.is_file():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    base_name = pdf_path.stem
    output_base = Path(output_dir) / base_name if output_dir else pdf_path.parent / base_name
    output_base.mkdir(parents=True, exist_ok=True)
    timing_output = Path(timings_output) if timings_output else (output_base / "timings.json")
    ingestion_timer = time.perf_counter()
    ingestion_timings: Dict[str, Any] = {
        "pdf": pdf_path.name,
        "stage": "ingestion",
        "unit": "seconds",
        "measurement": "wall_clock_time",
        "tasks": {},
    }

    log_name = OUTPUT_CONFIG["log_filename_format"].format(base_name=base_name)
    setup_logging(output_base / log_name)

    logging.info("=" * 70)
    logging.info("PDF INGESTION PIPELINE")
    logging.info("=" * 70)
    logging.info("Input:   %s", pdf_path)
    logging.info("Output:  %s", output_base)
    logging.info("Version: %s", PIPELINE_CONFIG["version"])
    logging.info("")
    logging.info("Strategy routing:")
    for task, routes in STRATEGY_ROUTING.items():
        mode = "fallback-chain" if task in ("metadata", "text", "sections") else "multi-collect"
        logging.info("\t%-10s [%s]  %s", task, mode,
                        " -> ".join(f"{s}:{v}" for s, v in routes.items() if v))
    logging.info("")

    # Open document once; pass to each extractor
    try:
        doc = fitz.open(str(pdf_path))
    except Exception as e:
        logging.error("Cannot open PDF: %s", e)
        ingestion_timings["total_seconds"] = _elapsed_seconds(ingestion_timer)
        ingestion_timings["status"] = "failed"
        ingestion_timings["error"] = str(e)
        _save_timing_file(timing_output, {"ingestion": ingestion_timings})
        raise RuntimeError(f"Cannot open PDF: {pdf_path}") from e

    try:
        manifest: Dict[str, Any] = {
            "document": {"file_name": pdf_path.name, "source_path": str(pdf_path.resolve()), "source_sha256": hashlib.sha256(pdf_path.read_bytes()).hexdigest()},
            "pipeline": {
                "version": PIPELINE_CONFIG["version"],
                "input_fingerprint": ingestion_fingerprint(pdf_path),
                "timestamp": datetime.datetime.now().isoformat(),
                "strategy_routing": STRATEGY_ROUTING,
                "strategy_enabled": STRATEGY_ENABLED,
            },
            "status": {},
            "artifacts": {},
            "logs": {},
        }

        # 1. Metadata (fallback chain)
        logging.info("Step 1/5 - Metadata")
        _task_timer = time.perf_counter()
        meta_ext = MetadataExtractor(pdf_path, output_base)
        used = None
        try:
            metadata, used = run_fallback_chain("metadata", meta_ext, doc, ingestion_timings["tasks"])
            if metadata:
                meta_path = meta_ext.save(metadata)
                manifest["document"].update({
                    "sha256": metadata.get("sha256"),
                    "page_count": metadata.get("page_count"),
                    "title": metadata.get("title"),
                    "authors": metadata.get("authors"),
                    "file_size_bytes": metadata.get("file_size_bytes"),
                })
                manifest["artifacts"]["metadata"] = {
                    "file": str(meta_path.relative_to(output_base)),
                    "strategy": used
                }
                manifest["status"]["metadata"] = "success"
            else:
                manifest["status"]["metadata"] = "failed"
        except Exception as e:
            logging.error("Metadata step failed: %s", e)
            manifest["status"]["metadata"] = "failed"
        _record_timing(ingestion_timings["tasks"], "metadata", _task_timer, status="failed" if manifest["status"].get("metadata") == "failed" else "completed", extra={"strategy_mode": "fallback-chain", "selected_strategy": used if "used" in locals() else None})
        manifest["logs"]["metadata"] = {
            "warnings": meta_ext.warnings,
            "errors": meta_ext.errors,
            "used_strategies": meta_ext.used_strategies,
            "strategy_log": meta_ext.get_strategy_report(),
        }

        # 2. Sections (fallback chain)
        logging.info("Step 2/5 - Sections")
        _task_timer = time.perf_counter()
        sec_ext = SectionExtractor(pdf_path, output_base)
        used = None
        try:
            sections, used = run_fallback_chain("sections", sec_ext, doc, ingestion_timings["tasks"])
            if sections:
                sec_path = sec_ext.save(sections)
                manifest["artifacts"]["sections"] = {
                    "file": str(sec_path.relative_to(output_base)),
                    "count": len(sections),
                    "strategy": used,
                }
                manifest["status"]["sections"] = "success"
            else:
                manifest["status"]["sections"] = "failed"
        except Exception as e:
            logging.error("Sections step failed: %s", e)
            manifest["status"]["sections"] = "failed"
        _record_timing(ingestion_timings["tasks"], "sections", _task_timer, status="failed" if manifest["status"].get("sections") == "failed" else "completed", extra={"strategy_mode": "fallback-chain", "selected_strategy": used if "used" in locals() else None})
        manifest["logs"]["sections"] = {
            "warnings": sec_ext.warnings,
            "errors": sec_ext.errors,
            "used_strategies": sec_ext.used_strategies,
            "strategy_log": sec_ext.get_strategy_report(),
        }

        # 3. Text (fallback chain)
        logging.info("Step 3/5 - Text")
        _task_timer = time.perf_counter()
        txt_ext = TextExtractor(pdf_path, output_base)
        used = None
        try:
            text, used = run_fallback_chain("text", txt_ext, doc, ingestion_timings["tasks"])
            if text:
                txt_path = txt_ext.save(text)
                manifest["artifacts"]["text"] = {
                    "file": str(txt_path.relative_to(output_base)),
                    "chars": len(text),
                    "strategy": used,
                    "page_quality": getattr(txt_ext, "page_quality", {}),
                }
                manifest["status"]["text"] = "success"
            else:
                manifest["status"]["text"] = "failed"
        except Exception as e:
            logging.error("Text step failed: %s", e)
            manifest["status"]["text"] = "failed"
        _record_timing(ingestion_timings["tasks"], "text", _task_timer, status="failed" if manifest["status"].get("text") == "failed" else "completed", extra={"strategy_mode": "fallback-chain", "selected_strategy": used if "used" in locals() else None})
        manifest["logs"]["text"] = {
            "warnings": txt_ext.warnings,
            "errors": txt_ext.errors,
            "used_strategies": txt_ext.used_strategies,
            "strategy_log": txt_ext.get_strategy_report(),
        }

        # 4. Figures (multi-collect)
        logging.info("Step 4/5 - Figures")
        _task_timer = time.perf_counter()
        nemotron_manager = None
        if NemotronManager is not None and any(
            STRATEGY_ROUTING.get(task, {}).get(slot) == "nemotron" and _strategy_enabled("nemotron")
            for task in ("figures", "tables")
            for slot in ("primary", "secondary", "tertiary")
        ):
            try:
                nemotron_manager = NemotronManager(render_dpi=300)
            except Exception as e:
                logging.warning("Nemotron manager unavailable: %s", e)

        if os.environ.get("INGESTION_REQUIRE_NEMOTRON", "0").lower() in {"1", "true", "yes"}:
            if nemotron_manager is None or not nemotron_manager.load_model():
                raise RuntimeError("Nemotron is required for this run but its source, dependencies or local weights are unavailable")

        fig_ext = FigureExtractor(pdf_path, output_base, nemotron_manager=nemotron_manager)
        try:
            figures, fig_counts = run_multi_collect("figures", fig_ext, doc, ingestion_timings["tasks"])
            if figures:

                # Save using the primary strategy tag as the file label
                primary_strat = STRATEGY_ROUTING["figures"]["primary"] or "combined"
                written_figures = fig_ext.save(figures, primary_strat)
                if len(written_figures) < sum(figure.get("img_obj") is not None for figure in figures):
                    raise RuntimeError("One or more figure images could not be saved")
                manifest["artifacts"]["figures"] = {
                    "count": len(figures),
                    "strategy_counts": fig_counts,
                }
                manifest["status"]["figures"] = "success"
            else:
                manifest["status"]["figures"] = "partial"
        except Exception as e:
            logging.error("Figures step failed: %s", e)
            manifest["status"]["figures"] = "failed"
        _record_timing(ingestion_timings["tasks"], "figures", _task_timer, status="failed" if manifest["status"].get("figures") == "failed" else "completed", extra={"strategy_mode": "multi-collect", "strategy_counts": fig_counts if "fig_counts" in locals() else {}})
        manifest["logs"]["figures"] = {
            "warnings": fig_ext.warnings,
            "errors": fig_ext.errors,
            "used_strategies": fig_ext.used_strategies,
            "strategy_log": fig_ext.get_strategy_report(),
        }

        # 5. Tables (multi-collect)
        logging.info("Step 5/5 - Tables")
        _task_timer = time.perf_counter()
        tbl_ext = TableExtractor(pdf_path, output_base, nemotron_manager=nemotron_manager)
        try:
            tables, tbl_counts = run_multi_collect("tables", tbl_ext, doc, ingestion_timings["tasks"])
            if tables:
                primary_strat = STRATEGY_ROUTING["tables"]["primary"] or "combined"
                written_tables = tbl_ext.save(tables, primary_strat)
                if len(written_tables) != len(tables):
                    raise RuntimeError("One or more table artefacts could not be saved")
                manifest["artifacts"]["tables"] = {
                    "count": len(tables),
                    "strategy_counts": tbl_counts,
                }
                manifest["status"]["tables"] = "success"
            else:
                manifest["status"]["tables"] = "partial"
        except Exception as e:
            logging.error("Tables step failed: %s", e)
            manifest["status"]["tables"] = "failed"
        _record_timing(ingestion_timings["tasks"], "tables", _task_timer, status="failed" if manifest["status"].get("tables") == "failed" else "completed", extra={"strategy_mode": "multi-collect", "strategy_counts": tbl_counts if "tbl_counts" in locals() else {}})
        manifest["logs"]["tables"] = {
            "warnings": tbl_ext.warnings,
            "errors": tbl_ext.errors,
            "used_strategies": tbl_ext.used_strategies,
            "strategy_log": tbl_ext.get_strategy_report(),
        }

        ingestion_timings["total_seconds"] = _elapsed_seconds(ingestion_timer)
        mandatory_ok = manifest["status"].get("text") == "success"
        ingestion_timings["status"] = "completed" if mandatory_ok else "failed"
        _save_timing_file(timing_output, {"ingestion": ingestion_timings})

        manifest["pipeline"]["nemotron_runtime"] = {
            "requested": bool(nemotron_manager),
            "model_loaded": bool(nemotron_manager and nemotron_manager.model is not None),
            "page_errors": getattr(nemotron_manager, "page_errors", {}) if nemotron_manager else {},
            "load_error": getattr(nemotron_manager, "load_error", None) if nemotron_manager else "Manager unavailable or strategy not requested",
            "note": "Metadata/section heuristic slots do not demonstrate neural model availability.",
        }
        manifest["pipeline"]["status"] = ("completed" if mandatory_ok and not any(v == "failed" for v in manifest["status"].values()) else "partial" if mandatory_ok else "failed")
        manifest["pipeline"]["artifact_inventory"] = artifact_inventory(output_base)

        # Save manifest
        manifest_path = output_base / OUTPUT_CONFIG["manifest_filename"]
        try:
            with open(manifest_path, "w", encoding="utf-8") as fh:
                json.dump(manifest, fh, indent=2, ensure_ascii=False)
            logging.info("Manifest -> %s", manifest_path)
        except Exception as e:
            raise RuntimeError("Failed to save ingestion manifest") from e

        # Summary
        logging.info("=" * 70)
        logging.info("SUMMARY")
        logging.info("=" * 70)
        logging.info("Title:    %s", manifest["document"].get("title", "N/A"))
        logging.info("Pages:    %s", manifest["document"].get("page_count", "N/A"))
        logging.info("Sections: %s", manifest["artifacts"].get("sections", {}).get("count", 0))
        logging.info("Figures:  %s", manifest["artifacts"].get("figures", {}).get("count", 0))
        logging.info("Tables:   %s", manifest["artifacts"].get("tables", {}).get("count", 0))
        logging.info("")
        logging.info("Step status:")
        for step, status in manifest["status"].items():
            icon = "\u2713" if status == "success" else ("~" if status == "partial" else "\u2717")
            logging.info("\t%s %s: %s", icon, step, status)
        logging.info("=" * 70)

        if not mandatory_ok:
            raise RuntimeError("Ingestion failed: no valid narrative text produced")
        if os.environ.get("INGESTION_REQUIRE_NEMOTRON", "0").lower() in {"1", "true", "yes"} and manifest["pipeline"]["nemotron_runtime"]["page_errors"]:
            raise RuntimeError("Required detector inference failed on one or more pages")
        return manifest
    finally:
        doc.close()


def run_pipeline(pdf_path_str: str, output_dir: Optional[str] = None, timings_output: Optional[str] = None, *, force: bool = False) -> Dict[str, Any]:
    """
    Build an isolated generation and publish it after mandatory validation.

    Previous generations are archived; failure never mixes evidence into them.
    """
    reuse_timer = time.perf_counter()
    pdf = Path(pdf_path_str).resolve()
    parent = Path(output_dir).resolve() if output_dir else pdf.parent
    parent.mkdir(parents=True, exist_ok=True)
    target = parent / pdf.stem
    with artifact_lock(parent / ".locks" / (pdf.stem + ".ingestion.lock")):
        if not force:
            try:
                prior = json.loads((target / "manifest.json").read_text(encoding="utf-8"))
                if (prior.get("pipeline", {}).get("input_fingerprint") == ingestion_fingerprint(pdf)
                        and prior.get("pipeline", {}).get("status") == "completed"
                        and prior.get("status", {}).get("text") == "success"
                        and verify_artifact_inventory(target, prior)):
                    _save_timing_file(Path(timings_output) if timings_output else target / "timings.json",
                                      {"ingestion": {"pdf": pdf.name, "status": "reused_verified_generation", "total_seconds": _elapsed_seconds(reuse_timer)}})
                    return prior
            except (OSError, ValueError, TypeError):
                pass
        staging = Path(tempfile.mkdtemp(prefix="." + pdf.stem + ".staging_", dir=parent))
        generated = staging / pdf.stem
        previous = None
        try:
            manifest = _run_generation(str(pdf), str(staging), timings_output)
            if manifest.get("document", {}).get("source_sha256") and file_sha256(pdf) != manifest["document"]["source_sha256"]:
                raise RuntimeError("Source PDF changed while ingestion was running")
            manifest["pipeline"]["generation"] = uuid.uuid4().hex
            atomic_json(generated / "manifest.json", manifest)
            if target.exists():
                previous = parent / ".history" / pdf.stem / uuid.uuid4().hex
                previous.parent.mkdir(parents=True, exist_ok=True)
                target.rename(previous)
            try:
                generated.rename(target)
            except BaseException:
                if previous is not None and not target.exists():
                    previous.rename(target)
                raise
            return manifest
        except BaseException:
            if generated.exists():
                failed = parent / ".failed" / pdf.stem / uuid.uuid4().hex
                failed.parent.mkdir(parents=True, exist_ok=True)
                generated.rename(failed)
            raise
        finally:
            shutil.rmtree(staging, ignore_errors=True)


# CLI
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="PDF Ingestion Pipeline",
        epilog=(
            "Examples:\n"
            "  python3 -m ingestion_pipeline.run_ingestion_pipeline paper.pdf\n"
            "  python3 -m ingestion_pipeline.run_ingestion_pipeline /path/to/folder -o /out\n"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--force", action="store_true", help="Rebuild even when the verified ingestion contract matches")
    parser.add_argument("input_path", help="Path to a PDF file OR a directory containing PDFs")
    parser.add_argument("-o", "--output", default=None, help="Output directory")
    parser.add_argument("--timings-output", default=None, help="Path to the per-PDF consolidated timings JSON file.")
    args = parser.parse_args()

    input_path = Path(args.input_path)

    # 1. If it is a single PDF
    if input_path.is_file() and input_path.suffix.lower() == ".pdf":
        try:
            run_pipeline(str(input_path), args.output, args.timings_output, force=args.force)
        except Exception:
            logging.exception("Ingestion failed")
            sys.exit(1)

    # 2. If it is a directory
    elif input_path.is_dir():
        pdf_files = sorted(input_path.glob("*.pdf"))
        failed_count = 0
        if args.timings_output:
            parser.error("--timings-output is per document and cannot be used with directory input")
        if not pdf_files:
            print(f"No PDF files found in directory: {input_path}")
            sys.exit(1)
        else:
            print(f"Found {len(pdf_files)} PDF(s) in {input_path}. Starting ingestion...")
            for i, pdf_file in enumerate(pdf_files, 1):
                print(f"\n>>> Processing ({i}/{len(pdf_files)}): {pdf_file.name}")
                try:
                    run_pipeline(str(pdf_file), args.output, args.timings_output, force=args.force)
                except Exception as e:
                    print(f"Error processing {pdf_file.name}: {e}")
                    failed_count += 1
            if failed_count:
                sys.exit(1)

    # 3. Invalid path
    else:
        print(f"Invalid input path: {input_path}. Must be a PDF file or a directory containing PDFs.")
        sys.exit(1)

