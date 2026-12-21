"""
Tests for ingestion isolation, rating validation and scoring.
"""

from __future__ import annotations

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from evaluation.common import digest, file_digest, read_csv, read_json, write_csv, write_json
from evaluation.ingestion import (EFFECTIVE_METHODS, OBSERVATION_COLUMNS,
                                  run_ingestion_benchmark, score_ingestion)


class IngestionScoringTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.results = self.root / "benchmark"
        self.results.mkdir()
        self.pdf = self.root / "paper.pdf"
        self.pdf.write_bytes(b"unchanging reference document")
        self.source_sha256 = file_digest(self.pdf)
        manifest = {"version": 1, "schema": {"fields": []},
                    "documents": [{"document_id": "paper", "source_sha256": self.source_sha256, "pdf": str(self.pdf)}]}
        self.records = [{"document_id": "paper", "source_sha256": self.source_sha256, "task": "tables",
                         "strategy": strategy, "status": status, "effective_method": strategy,
                         "seconds": .1} for strategy, status in
                        (("pymupdf4llm", "completed"), ("nemotron", "unavailable"), ("heuristic", "empty"))]
        (self.results / "results.jsonl").write_text("\n".join(json.dumps(r) for r in self.records) + "\n")
        write_json(self.results / "metadata.json", {"version": 1, "manifest": manifest,
                   "manifest_sha256": digest(manifest), "timing_protocol": "shared preprocessing",
                   "tasks": ["tables"], "strategies": [r["strategy"] for r in self.records],
                   "include_combined": False, "status": "completed",
                   "results_sha256": file_digest(self.results / "results.jsonl")})
        self.ratings = self.root / "ratings.csv"
        self.rows = [dict(row) for row in self.records]
        self.save()

    def save(self):
        write_csv(self.ratings, OBSERVATION_COLUMNS, self.rows)

    def score(self):
        output = self.root / "scores"
        score_ingestion(self.results, self.ratings, output)
        return read_json(output / "summary.json")

    def test_unjudged_outputs_are_never_accuracy_successes(self):
        summary = self.score()
        self.assertEqual(summary["fully_rated"], 0)
        self.assertTrue(all(group["correctness_mean"] is None for group in summary["groups"]))
        nemotron = next(g for g in summary["groups"] if g["strategy"] == "nemotron")
        self.assertEqual(nemotron["status_counts"], {"unavailable": 1})

    def test_empty_result_may_be_manually_correct_when_no_table_exists(self):
        self.rows[2].update(correctness="1", coverage="1", structure="1", reference_count="0",
                            matched_count="0", false_positive_count="0")
        self.save()
        group = next(g for g in self.score()["groups"] if g["strategy"] == "heuristic")
        self.assertEqual(group["correctness_mean"], 1)
        self.assertIsNone(group["detection_recall"])

    def test_unavailable_method_cannot_be_marked_correct(self):
        self.rows[1]["correctness"] = "1"
        self.save()
        with self.assertRaisesRegex(ValueError, "Unavailable/failed"):
            self.score()

    def test_detection_counts_are_separate_from_quality_ratings(self):
        self.rows[0].update(correctness=".5", coverage=".5", structure="0", reference_count="4",
                            matched_count="2", false_positive_count="1")
        self.save()
        group = next(g for g in self.score()["groups"] if g["strategy"] == "pymupdf4llm")
        self.assertEqual(group["correctness_mean"], .5)
        self.assertEqual(group["detection_recall"], .5)
        self.assertAlmostEqual(group["detection_precision"], 2 / 3)

    def test_rating_identity_and_ranges_checked(self):
        self.rows[0]["source_sha256"] = "different"
        self.save()
        with self.assertRaisesRegex(ValueError, "PDF identity"):
            self.score()
        self.rows[0].update(source_sha256=self.source_sha256, correctness="nan")
        self.save()
        with self.assertRaisesRegex(ValueError, "Ratings must"):
            self.score()

    def test_duplicate_ratings_rejected(self):
        self.rows.append(dict(self.rows[0]))
        self.save()
        with self.assertRaisesRegex(ValueError, "Duplicate or unknown"):
            self.score()

    def test_partial_detection_counts_rejected(self):
        self.rows[0]["reference_count"] = "4"
        self.save()
        with self.assertRaisesRegex(ValueError, "all three"):
            self.score()

    def test_all_routes_must_use_same_predeclared_reference_count(self):
        self.rows[0].update(reference_count="4", matched_count="2", false_positive_count="1")
        self.rows[2].update(reference_count="0", matched_count="0", false_positive_count="0")
        self.save()
        with self.assertRaisesRegex(ValueError, "match across routes"):
            self.score()

    def test_truncated_or_modified_benchmark_not_scored_as_complete(self):
        metadata = read_json(self.results / "metadata.json")
        metadata["status"] = "interrupted_or_failed"
        write_json(self.results / "metadata.json", metadata)
        with self.assertRaisesRegex(ValueError, "did not finish"):
            self.score()
        metadata["status"] = "completed"
        write_json(self.results / "metadata.json", metadata)
        with (self.results / "results.jsonl").open("a") as stream:
            stream.write("\n")
        with self.assertRaisesRegex(ValueError, "changed after execution"):
            self.score()

    def test_changed_source_pdf_rejected_before_scoring(self):
        self.pdf.write_bytes(b"another source")
        with self.assertRaisesRegex(ValueError, "Reference PDF changed"):
            self.score()

    def test_changed_rating_artifact_binding_rejected(self):
        self.rows[0]["artifact"] = "other_method/result.json"
        self.save()
        with self.assertRaisesRegex(ValueError, "Rating artifact identity"):
            self.score()


@unittest.skipUnless(importlib.util.find_spec("fitz"), "PDF execution tests need PyMuPDF; scoring does not")
class IngestionBenchmarkTests(unittest.TestCase):
    def setUp(self):
        import fitz
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.pdf = self.root / "paper.pdf"
        with fitz.open() as doc:
            page = doc.new_page()
            page.insert_text((72, 72), "A reference article\nMethods and Results")
            doc.save(self.pdf)
        self.paper = self.root / "paper"
        self.paper.mkdir()
        (self.paper / "original.json").write_text('{"keep":true}')
        schema = {"fields": [{"field_name": "a_user_defined_field"}]}
        self.manifest = self.root / "manifest.json"
        write_json(self.manifest, {"version": 1, "schema": schema, "schema_sha256": digest(schema),
                   "documents": [{"document_id": "paper", "pdf": str(self.pdf), "paper_dir": str(self.paper),
                                  "source_sha256": file_digest(self.pdf), "pages": 1}]})
        self.calls = []

    def factory(self, task, pdf, output, manager):
        from ingestion_pipeline.extractors.base_extractor import BaseExtractor
        calls = self.calls

        class Extractor(BaseExtractor):
            def result(self, strategy, doc):
                calls.append((task, strategy, file_digest(pdf), str(output)))
                if task == "text":
                    return "=== Page 1 ===\nMethods and Results"
                if task == "metadata":
                    return {"title": "A reference article", "strategy": strategy}
                return [{"page": 1, "bbox": [0, 0, 10, 10], "caption": "Table 1 reference",
                         "source": strategy}]

            def extract_pymupdf4llm(self, doc):
                return self.result("pymupdf4llm", doc)

            def extract_nemotron(self, doc):
                return self.result("nemotron", doc)

            def extract_heuristic(self, doc):
                return self.result("heuristic", doc)

        return Extractor(pdf, output)

    def test_same_source_all_routes_and_isolated_outputs(self):
        output = self.root / "benchmark"
        run_ingestion_benchmark(self.manifest, output, tasks=("text", "metadata"),
                                include_combined=False, extractor_factory=self.factory)
        self.assertEqual(len(self.calls), 6)
        self.assertEqual({c[2] for c in self.calls}, {file_digest(self.pdf)})
        self.assertTrue(all(Path(c[3]).is_relative_to(output) for c in self.calls))
        self.assertEqual((self.paper / "original.json").read_text(), '{"keep":true}')
        self.assertEqual(list(self.paper.iterdir()), [self.paper / "original.json"])
        self.assertEqual(read_json(output / "metadata.json")["manifest_sha256"], digest(read_json(self.manifest)))

    def test_changed_saved_output_is_not_scored(self):
        output = self.root / "benchmark"
        run_ingestion_benchmark(self.manifest, output, tasks=("text",),
                                include_combined=False, extractor_factory=self.factory)
        rows = read_csv(output / "observations.csv")
        (output / rows[0]["artifact"]).write_text("different extracted content")
        with self.assertRaisesRegex(ValueError, "artifact changed"):
            score_ingestion(output, output / "observations.csv", self.root / "scores")

    def test_dry_run_does_not_create_files_or_load_extractors(self):
        output = self.root / "benchmark"
        with patch("evaluation.ingestion._prepare_shared", side_effect=AssertionError("loaded models")):
            result = run_ingestion_benchmark(self.manifest, output, dry_run=True)
        self.assertEqual(result["status"], "dry_run")
        self.assertFalse(output.exists())

    def test_source_change_blocks_benchmark_before_any_outputs(self):
        self.pdf.write_bytes(b"changed source")
        output = self.root / "benchmark"
        with self.assertRaisesRegex(ValueError, "PDF identity changed"):
            run_ingestion_benchmark(self.manifest, output, extractor_factory=self.factory)
        self.assertFalse(output.exists())

    def test_protect_original_paper_artefacts(self):
        with self.assertRaisesRegex(ValueError, "outside existing"):
            run_ingestion_benchmark(self.manifest, self.paper / "bench", dry_run=True)

    def test_aliases_are_not_advertised_as_independent_detectors(self):
        self.assertIn("no Nemotron", EFFECTIVE_METHODS["metadata"]["nemotron"])
        self.assertIn("alias", EFFECTIVE_METHODS["sections"]["nemotron"])

    def test_unavailable_detector_not_silently_counted_as_heuristic_success(self):
        output = self.root / "benchmark"
        resources = ({}, {"nemotron": {"available": False, "error": "No local model"}})
        with patch("evaluation.ingestion._prepare_shared", return_value=resources):
            run_ingestion_benchmark(self.manifest, output, tasks=("text",), strategies=("nemotron",),
                                    include_combined=False)
        record = json.loads((output / "results.jsonl").read_text())
        self.assertEqual(record["status"], "unavailable")
        self.assertEqual(record["artifact"], "")

    @unittest.skipUnless(importlib.util.find_spec("pymupdf4llm"), "Combined replay imports production extractors")
    def test_combined_uses_real_priority_and_dedup_without_new_extractions(self):
        output = self.root / "benchmark"
        run_ingestion_benchmark(self.manifest, output, tasks=("metadata", "tables"),
                                extractor_factory=self.factory)
        self.assertEqual(len(self.calls), 6)
        records = [json.loads(line) for line in (output / "results.jsonl").read_text().splitlines()]
        metadata = next(r for r in records if r["task"] == "metadata" and r["strategy"] == "combined")
        tables = next(r for r in records if r["task"] == "tables" and r["strategy"] == "combined")
        self.assertEqual(metadata["routing"]["selected_strategy"], "pymupdf4llm")
        self.assertEqual(tables["summary"]["items"], 1)
        self.assertEqual(tables["routing"]["accepted_by_slot"], {"primary": 1, "secondary": 0, "tertiary": 0})
        self.assertIn("routing replay only", read_json(output / "metadata.json")["timing_protocol"])


if __name__ == "__main__":
    unittest.main()
