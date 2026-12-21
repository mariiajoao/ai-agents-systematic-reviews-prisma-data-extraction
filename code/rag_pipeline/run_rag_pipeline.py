"""
RAG Pipeline Runner - local embeddings (sentence-transformers).

Consumes the output of the ingestion pipeline (text.txt, tables/, figures/, sections.json, manifest.json)
and indexes it in ChromaDB, using a local sentence-transformers model.
"""

import argparse
import json
import logging
import sys
import os
import time

from pathlib import Path

from .config import (
    CACHE_CONFIG,
    CHROMA_CONFIG,
    CHUNKING_CONFIG,
    EMBEDDING_CONFIG,
    LOGGING_CONFIG
)
from .contracts import index_contract, canonical_hash, atomic_json, artifact_lock
from ingestion_pipeline.contracts import verify_artifact_inventory
from .rag.chunker import Chunker
from .rag.indexer import Indexer


def _elapsed_seconds(start: float) -> float:
    return round(time.perf_counter() - start, 3)


def _save_timings(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def index_paper(paper_dir: Path, embedding_config: dict, timings_path: Path | None = None, *, force: bool = False) -> dict:
    """
    Build a complete immutable index generation, then publish its manifest.
    """
    paper_dir = Path(paper_dir)
    reuse_timer = time.perf_counter()
    with artifact_lock(paper_dir.parent / ".locks" / (paper_dir.name + ".ingestion.lock")), artifact_lock(paper_dir / ".locks" / "index.lock"):
        manifest_path = paper_dir / "manifest.json"
        if not manifest_path.exists():
            raise FileNotFoundError(f"manifest.json missing in {paper_dir}; run ingestion first")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("status", {}).get("text") != "success" or not verify_artifact_inventory(paper_dir, manifest):
            raise ValueError("Ingestion artefacts are incomplete, changed or have no verified inventory; rerun ingestion")
        expected = index_contract(paper_dir, embedding_config, CHUNKING_CONFIG, CHROMA_CONFIG)
        fingerprint = canonical_hash(expected)
        prior = manifest.get("rag_pipeline", {})
        if not force and prior.get("input_fingerprint") == fingerprint and prior.get("status") == "indexed":
            import chromadb
            client = chromadb.PersistentClient(path=str(paper_dir / CHROMA_CONFIG["persist_dir"]))
            try:
                collection = client.get_collection(name=prior["collection"])
                if collection.count() == prior.get("chunks_total") and (collection.metadata or {}).get("embedding_identity") == canonical_hash(expected["embedding"]):
                    timing_target = timings_path or paper_dir / "timings.json"
                    try:
                        timing_payload = json.loads(timing_target.read_text(encoding="utf-8")) if timing_target.exists() else {}
                    except (OSError, ValueError):
                        timing_payload = {}
                    timing_payload["rag"] = {"status": "reused_verified_generation", "total_seconds": _elapsed_seconds(reuse_timer)}
                    atomic_json(timing_target, timing_payload)
                    return {"paper_id": paper_dir.name, "total_chunks": collection.count(), "collection_name": collection.name,
                            "embedding_model": embedding_config["model_name"], "reused": True}
            except Exception as exc:
                logging.warning("Prior index cannot be reused: %s", exc)
        timer = time.perf_counter()
        rag_timings = {"pdf": manifest.get("document", {}).get("file_name", paper_dir.name), "stage": "rag",
                       "unit": "seconds", "measurement": "wall_clock_time", "substeps": {}}
        indexer = None
        published = False
        try:
            step = time.perf_counter()
            indexer = Indexer(paper_dir, embedding_config, CHROMA_CONFIG, CACHE_CONFIG)
            rag_timings["substeps"]["indexer_initialization"] = {"seconds": _elapsed_seconds(step), "status": "completed"}
            step = time.perf_counter()
            model = indexer.embedder._model
            chunks = Chunker(paper_dir, CHUNKING_CONFIG, encoder_tokenizer=getattr(model, "tokenizer", None),
                             encoder_max_tokens=getattr(model, "max_seq_length", None)).chunk_all()
            if not chunks:
                raise ValueError("No valid chunks produced")
            rag_timings["substeps"]["chunking"] = {"seconds": _elapsed_seconds(step), "status": "completed", "chunks": len(chunks)}
            by_type = {}
            for chunk in chunks:
                kind = chunk["metadata"].get("content_type", "unknown")
                by_type[kind] = by_type.get(kind, 0) + 1
            indexer.index(chunks)
            rag_timings["substeps"].update(indexer.last_timings)
            stats = indexer.get_stats()

            # Resolve identity again after loading, including any newly cached model snapshot.
            expected = index_contract(paper_dir, embedding_config, CHUNKING_CONFIG, CHROMA_CONFIG)
            if expected["artifacts"] != manifest["pipeline"]["artifact_inventory"] or canonical_hash(expected["embedding"]) != indexer.embedder.identity_hash:
                raise RuntimeError("Source artefacts or encoder changed during indexing; rebuild from a stable generation")
            manifest["rag_pipeline"] = {"status": "indexed", "chunks_total": stats["total_chunks"], "chunks_by_type": by_type,
                                        "collection": stats["collection_name"], "generation": stats["collection_name"],
                                        "embedding_model": embedding_config["model_name"], "embedding_identity": indexer.embedder.identity_hash,
                                        "input_fingerprint": canonical_hash(expected), "contract": expected,
                                        "chroma_persist_dir": CHROMA_CONFIG["persist_dir"]}
            atomic_json(manifest_path, manifest)
            published = True
            rag_timings["status"] = "completed"
            stats["reused"] = False
            return stats
        except BaseException:
            rag_timings["status"] = "failed"
            if indexer is not None and not published:
                try:
                    indexer.client.delete_collection(name=indexer.collection.name)
                except Exception:
                    logging.exception("Could not remove unpublished index generation")
            raise
        finally:
            rag_timings["total_seconds"] = _elapsed_seconds(timer)
            target = timings_path or paper_dir / "timings.json"
            try:
                timings = json.loads(target.read_text(encoding="utf-8")) if target.exists() else {}
            except (OSError, ValueError):
                timings = {}
            timings["rag"] = rag_timings
            atomic_json(target, timings)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="RAG Indexing Pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--paper-dir",
        help="Paper output directory, or parent directory when using --batch.",
    )
    parser.add_argument("--force", action="store_true", help="Rebuild even when the verified index contract matches")
    parser.add_argument(
        "--batch",
        action="store_true",
        help="Index all subdirectories that contain a manifest.json.",
    )
    parser.add_argument(
        "--timings-output",
        default=None,
        help="Path to the per-PDF consolidated timings JSON file.",
    )
    parser.add_argument(
        "--model",
        default=None,
        help=(
            "Override the embedding model (HuggingFace name). "
            "Default: from config.py EMBEDDING_CONFIG['model_name']."
        ),
    )
    parser.add_argument("--model-path", default=None, help="Local directory corresponding to --model; loads without network")
    parser.add_argument("--model-revision", default=None, help="Pinned revision for the selected embedding model")
    parser.add_argument("--query-instruction", default=None, help="Query prefix required by the selected encoder")
    args = parser.parse_args()

    # Logging setup
    logging.basicConfig(
        level=getattr(logging, LOGGING_CONFIG["level"], logging.INFO),
        format=LOGGING_CONFIG["console_format"],
    )

    if not args.paper_dir:
        logging.error("--paper-dir is required.")
        sys.exit(1)

    paper_path = Path(args.paper_dir)
    if not paper_path.exists():
        logging.error("Path does not exist: %s", paper_path)
        sys.exit(1)

    # Allow CLI override of the embedding model.
    embedding_config = dict(EMBEDDING_CONFIG)
    if args.model:
        if args.model != embedding_config["model_name"]:
            # A path/revision/instruction belongs to the configured encoder, not any override.
            embedding_config["local_model_path"] = None
            embedding_config["revision"] = None
            embedding_config["query_instruction"] = ""
        embedding_config["model_name"] = args.model
        logging.info("Embedding model overridden to: %s", args.model)

    if args.model_path is not None:
        embedding_config["local_model_path"] = args.model_path
    if args.model_revision is not None:
        embedding_config["revision"] = args.model_revision
    if args.query_instruction is not None:
        embedding_config["query_instruction"] = args.query_instruction

    if args.batch:
        if args.timings_output:
            parser.error("--timings-output cannot be shared across batch documents")
        papers = sorted(
            d
            for d in paper_path.iterdir()
            if d.is_dir() and (d / "manifest.json").exists()
        )
        logging.info("Batch mode: %d papers found.", len(papers))

        success, failed = 0, 0
        for paper_dir in papers:
            try:
                stats = index_paper(paper_dir, embedding_config, Path(args.timings_output) if args.timings_output else None, force=args.force)
                logging.info(
                    "\t\u2713 %s - %d chunks.", paper_dir.name, stats["total_chunks"]
                )
                success += 1
            except Exception as exc:
                logging.error("\u2717 %s - %s", paper_dir.name, exc)
                failed += 1

        logging.info(
            "Batch complete: %d/%d succeeded, %d failed.",
            success,
            len(papers),
            failed,
        )

        if failed or not papers:
            sys.exit(1)

    else:
        try:
            stats = index_paper(paper_path, embedding_config, Path(args.timings_output) if args.timings_output else None, force=args.force)
        except Exception as exc:
            logging.error("Indexing failed: %s", exc, exc_info=True)
            sys.exit(1)

        print("\n\u2713 RAG Indexing Complete!")
        print(f"\tPaper:      {stats['paper_id']}")
        print(f"\tChunks:     {stats['total_chunks']}")
        print(f"\tCollection: {stats['collection_name']}")
        print(f"\tModel:      {stats['embedding_model']}")


if __name__ == "__main__":
    main()

