"""
Run with python3 -m evaluation; scoring needs only Python's standard library.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(description="Focused thesis evaluation: preparation, retrieval, extraction and human verification")
    commands = root.add_subparsers(dest="command", required=True)
    p = commands.add_parser("prepare", help="Create manifest and empty gold/evidence templates")
    pdf_input = p.add_mutually_exclusive_group(required=True)
    pdf_input.add_argument("--pdf", type=Path, help="Prepare exactly one PDF, without scanning the corpus")
    pdf_input.add_argument("--pdf-dir", type=Path, help="Optional directory/subset preparation")
    p.add_argument("--schema", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--document", action="append", help="Optional document ID subset; repeat for several")
    p.add_argument("--sample-documents", type=int, help="Optional reproducible random subset, chosen before examining results")
    p.add_argument("--seed", type=int, default=42)
    p = commands.add_parser("gold-map", help="Draft an explicit mapping from wide CSV columns to schema fields")
    p.add_argument("--schema", type=Path, required=True)
    p.add_argument("--gold", type=Path, required=True)
    p.add_argument("--id-column", required=True)
    p.add_argument("--id-normalisation", choices=["identity", "spaces_to_underscores"], default="identity")
    p.add_argument("--output", type=Path, required=True)
    p = commands.add_parser("import-gold", help="Import a wide human reference preserving all source values")
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--gold", type=Path, required=True)
    p.add_argument("--mapping", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p = commands.add_parser("ingestion", help="Compare document-processing methods in isolated evaluation directories")
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--task", choices=["metadata", "text", "sections", "tables", "figures"], action="append")
    p.add_argument("--strategy", choices=["pymupdf4llm", "nemotron", "heuristic"], action="append")
    p.add_argument("--no-combined", action="store_true", help="Omit production-routing replay over saved method outputs")
    p.add_argument("--dry-run", action="store_true")
    p = commands.add_parser("score-ingestion", help="Summarise independent manual ratings of ingestion outputs")
    p.add_argument("--results", type=Path, required=True)
    p.add_argument("--ratings", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p = commands.add_parser("copy-gold", help="Copy existing gold rows to a preselected document subset")
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--gold", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    for name, help_text in (("annotations", "Export A/B/final values for independent manual rating"),
                            ("freeze-queries", "Freeze recorded query plans for all selected documents")):
        p = commands.add_parser(name, help=help_text)
        p.add_argument("--manifest", type=Path, required=True)
        p.add_argument("--run", type=Path, required=True)
        p.add_argument("--output", type=Path, required=True)
        if name == "annotations":
            p.add_argument("--gold", type=Path)
            p.add_argument("--reference-scope", choices=["published_gold", "primary_pdf"], default="published_gold")
            p.add_argument("--reference-source", type=Path, help="JSON identifying the published reference source")
    for name, help_text in (("query-checks", "Export small query ratings against schema and published reference"),
                            ("representation", "Read published chunks and inspect source/page/literal preservation")):
        p = commands.add_parser(name, help=help_text)
        p.add_argument("--manifest", type=Path, required=True)
        p.add_argument("--gold", type=Path, required=True)
        if name == "query-checks":
            p.add_argument("--queries", type=Path, required=True)
        p.add_argument("--output", type=Path, required=True)
    p = commands.add_parser("score-query-checks", help="Summarise the single evaluator's query ratings")
    p.add_argument("--checks", type=Path, required=True)
    p.add_argument("--ratings", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p = commands.add_parser("audit-cases", help="Inspect saved failure states and provenance traces for one PDF")
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    for name in ("score-retrieval-gold", "score-ingestion-gold"):
        p = commands.add_parser(name, help="Literal published-gold diagnostics; no semantic evidence claims")
        p.add_argument("--manifest", type=Path, required=True)
        p.add_argument("--gold", type=Path, required=True)
        p.add_argument("--results", type=Path, required=True)
        p.add_argument("--output", type=Path, required=True)
        if name == "score-retrieval-gold":
            p.add_argument("--k", type=int, nargs="+", default=[1, 5, 10])
    p = commands.add_parser("aggregate-scores", help="Pool already-scored PDFs of one condition offline")
    p.add_argument("--scores", type=Path, nargs="+", required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--bootstrap-samples", type=int, default=2000)
    p.add_argument("--seed", type=int, default=42)
    p = commands.add_parser("score", help="Evaluate outputs using gold and optional independent ratings")
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--gold", type=Path, required=True)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--ratings", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--label", default="full")
    p.add_argument("--bootstrap-samples", type=int, default=2000)
    p.add_argument("--seed", type=int, default=42)
    p = commands.add_parser("retrieval", help="Replay fixed queries in lexical/dense/hybrid modes, without LLM")
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--queries", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--top-k", type=int, default=10)
    p.add_argument("--mode", choices=["dense_only", "lexical_only", "hybrid"], action="append")
    p.add_argument("--variant", choices=["hybrid_no_lexical_reserve", "hybrid_no_neighbours"], action="append")
    p = commands.add_parser("score-retrieval", help="Measure annotated literal evidence coverage and bounded MRR")
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--evidence", type=Path, required=True)
    p.add_argument("--results", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--k", type=int, nargs="+", default=[1, 5, 10])
    p = commands.add_parser("run", help="Run controlled single_a, dual or dual_no_recovery with fixed queries")
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--queries", type=Path, required=True)
    p.add_argument("--configuration", choices=["single_a", "dual", "dual_no_recovery"], required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--base-url", default="http://ollama:11434")
    p.add_argument("--model")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--preprocess", action="store_true", help="Run ingestion and indexing before extraction")
    p.add_argument("--dry-run", action="store_true", help="Show commands without running or writing artefacts")
    p = commands.add_parser("compare", help="Paired final-value comparison of controlled extraction runs")
    p.add_argument("--scores", type=Path, nargs=2, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--bootstrap-samples", type=int, default=2000)
    p.add_argument("--seed", type=int, default=42)
    return root


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    try:
        if args.command == "prepare":
            from .common import prepare
            result = prepare(args.pdf or args.pdf_dir, args.schema, args.output, document_ids=args.document,
                             sample_documents=args.sample_documents, seed=args.seed)
        elif args.command == "gold-map":
            from .reference import draft_mapping
            result = draft_mapping(args.schema, args.gold, args.output, id_column=args.id_column,
                                   id_normalisation=args.id_normalisation)
        elif args.command == "import-gold":
            from .reference import import_gold
            result = import_gold(args.manifest, args.gold, args.mapping, args.output)
        elif args.command == "ingestion":
            from .ingestion import TASKS, STRATEGIES, run_ingestion_benchmark
            result = run_ingestion_benchmark(args.manifest, args.output,
                tasks=tuple(args.task or TASKS), strategies=tuple(args.strategy or STRATEGIES),
                include_combined=not args.no_combined, dry_run=args.dry_run)
        elif args.command == "score-ingestion":
            from .ingestion import score_ingestion
            result = score_ingestion(args.results, args.ratings, args.output)
        elif args.command == "copy-gold":
            from .common import copy_gold
            result = copy_gold(args.manifest, args.gold, args.output)
        elif args.command == "annotations":
            from .scoring import prepare_annotations
            result = prepare_annotations(args.manifest, args.run, args.output,
                gold_path=args.gold, reference_scope=args.reference_scope, reference_source=args.reference_source)
        elif args.command == "query-checks":
            from .checks import query_checks
            result = query_checks(args.manifest, args.gold, args.queries, args.output)
        elif args.command == "score-query-checks":
            from .checks import score_query_checks
            result = score_query_checks(args.checks, args.ratings, args.output)
        elif args.command == "representation":
            from .checks import representation_checks
            result = representation_checks(args.manifest, args.gold, args.output)
        elif args.command == "audit-cases":
            from .checks import audit_cases
            result = audit_cases(args.manifest, args.run, args.output)
        elif args.command == "score-retrieval-gold":
            from .proxies import score_retrieval_gold
            result = score_retrieval_gold(args.manifest, args.gold, args.results, args.output, ks=args.k)
        elif args.command == "score-ingestion-gold":
            from .proxies import score_ingestion_gold
            result = score_ingestion_gold(args.manifest, args.gold, args.results, args.output)
        elif args.command == "aggregate-scores":
            from .aggregate import aggregate_scores
            result = aggregate_scores(args.scores, args.output, bootstrap_samples=args.bootstrap_samples, seed=args.seed)
        elif args.command == "score":
            from .scoring import score
            result = score(args.manifest, args.gold, args.run, args.ratings, args.output,
                           bootstrap_samples=args.bootstrap_samples, seed=args.seed, label=args.label)
        elif args.command == "freeze-queries":
            from .retrieval import freeze_queries
            result = freeze_queries(args.manifest, args.run, args.output)
        elif args.command == "retrieval":
            from .retrieval import run_retrieval
            result = run_retrieval(args.manifest, args.queries, args.output, top_k=args.top_k,
                                   modes=tuple(args.mode or ["dense_only", "lexical_only", "hybrid"]),
                                   variants=tuple(args.variant or ()))
        elif args.command == "score-retrieval":
            from .retrieval import score_retrieval
            result = score_retrieval(args.manifest, args.evidence, args.results, args.output, ks=tuple(args.k))
        elif args.command == "run":
            from .experiments import run_experiment
            result = run_experiment(args.manifest, args.queries, args.output,
                configuration=args.configuration, base_url=args.base_url, resume=args.resume,
                model=args.model, preprocess=args.preprocess, dry_run=args.dry_run)
            print(json.dumps(result, ensure_ascii=False, indent=2, default=str))
            return int(any(item.get("status") not in ("completed", "dry_run") for item in result))
        elif args.command == "compare":
            from .scoring import compare_experiments
            result = compare_experiments(args.scores, args.output, bootstrap_samples=args.bootstrap_samples, seed=args.seed)
        if args.command in ("score", "compare"):
            filename = "summary.json" if args.command == "score" else "comparison.json"
            print(args.output / filename)
            return 0
        print(result if isinstance(result, (str, Path)) else json.dumps(result, ensure_ascii=False, indent=2, default=str))
        return 0
    except ImportError as exc:
        print(f"Evaluation dependency unavailable: {exc}. Run retrieval/extraction in the existing app container.", file=sys.stderr)
        return 2
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f"Evaluation error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
