"""
Tests for the single-PDF protocol and the limits of reference-based evaluation.
"""

import json
import tempfile
import unittest
from pathlib import Path

from evaluation.aggregate import aggregate_scores
from evaluation.checks import audit_cases, query_checks, representation_checks, score_query_checks
from evaluation.common import digest, file_digest, prepare, read_csv, read_json, write_csv, write_json
from evaluation.ingestion import validated_ingestion_records
from evaluation.proxies import literal_present, score_ingestion_gold, score_retrieval_gold
from evaluation.retrieval import run_retrieval
from evaluation.scoring import compare_experiments, prepare_annotations, score


def fixture(root, identifier="document", final_value=42):
    schema = {"model": "example", "fields": [{"field_name": "measurement", "description": "Population size",
                "validation_constraints": {"type": "integer"}}]}
    pdf = root / (identifier + ".pdf")
    pdf.parent.mkdir(parents=True, exist_ok=True)
    pdf.write_bytes(("fixed PDF " + identifier).encode())
    paper = root / identifier
    paper.mkdir()
    text = paper / "text.txt"
    text.write_text("=== Page 1 ===\nThe population contains 42 participants.")
    document = {"document_id": identifier, "source_sha256": file_digest(pdf), "pdf": str(pdf),
                "paper_dir": str(paper), "pages": 1}
    manifest = {"version": 1, "schema": schema, "schema_sha256": digest(schema), "documents": [document]}
    path = root / "manifest.json"
    write_json(path, manifest)
    write_json(paper / "manifest.json", {"document": {"source_sha256": document["source_sha256"]},
        "pipeline": {"generation": "one", "artifact_inventory": {"text.txt": file_digest(text)}},
        "rag_pipeline": {"input_fingerprint": "fixed", "collection": identifier, "chunks_total": 1}})
    gold = root / "gold.csv"
    write_csv(gold, ["document_id", "field_name", "gold_status", "gold_value", "accepted_values", "notes"],
              [{"document_id": identifier, "field_name": "measurement", "gold_status": "present", "gold_value": "42"}])
    plans = {"measurement": {"field_name": "measurement", "plans": {
        agent: {"field_name": "measurement", "agent_id": agent, "queries": ["population size", "population size"]}
        for agent in ("A", "B")}}}
    queries = root / "queries"
    write_json(queries / "document.json", plans)
    write_json(queries / "queries_manifest.json", {"version": 1, "manifest_sha256": digest(manifest),
        "schema_sha256": manifest["schema_sha256"], "documents": [{"document_id": identifier,
        "source_sha256": document["source_sha256"], "query_plans": "document.json", "query_sha256": digest(plans)}]})
    run = root / "run"
    write_json(run / "schema_used.json", schema)
    write_json(run / identifier / "source_document.json", {"source_sha256": document["source_sha256"], "execution_status": "completed"})
    field = run / identifier / "fields/001_measurement"
    final = {"field_name": "measurement", "status": "found", "final_value": final_value,
        "evidence_excerpt": "42 participants", "verbatim": "The population contains 42 participants.",
        "location": {"page": 1, "source_file": "text.txt", "content_type": "narrative"}, "needs_human_review": False}
    write_json(field / "field_final.json", final)
    write_json(field / "query_plans.json", plans)
    for agent, value in (("a", 42), ("b", 43)):
        write_json(field / f"task_2{agent}_extractor_{agent}.json", {"fields": [{"field_name": "measurement", "status": "found", "value": value}]})
        write_json(field / f"task_2{agent}_evidence_packet.json", {"retrieved": []})
    return path, gold, queries, run, field


class ComponentChecksTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.manifest, self.gold, self.queries, self.run, self.field = fixture(self.root)

    def test_single_pdf_preparation_does_not_read_other_documents(self):
        from unittest.mock import patch
        source = Path(read_json(self.manifest)["documents"][0]["pdf"])
        (self.root / "unrelated.pdf").write_bytes(b"Other file")
        with patch.dict("sys.modules", {"fitz": None}):
            path = prepare(source, self.run / "schema_used.json", self.root / "prepared")
        manifest = read_json(path)
        self.assertEqual(len(manifest["documents"]), 1)
        self.assertEqual(manifest["sampling"]["corpus_documents"], 1)
        self.assertEqual(manifest["sampling"]["method"], "single_pdf")

    def test_query_checks_preserve_blank_ratings_and_show_duplicates(self):
        output = query_checks(self.manifest, self.gold, self.queries, self.root / "query_checks")
        rows = read_csv(output / "ratings.csv")
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]["distinct_queries"], "1")
        self.assertTrue(all(not row["adequacy"] for row in rows))
        scored = score_query_checks(output, output / "ratings.csv", self.root / "query_scores")
        self.assertIsNone(read_json(scored / "summary.json")["by_agent"]["A"]["adequacy"]["mean"])
        rows[0]["component_coverage"] = "0.5"
        write_csv(output / "ratings.csv", list(rows[0]), rows)
        scored = score_query_checks(output, output / "ratings.csv", self.root / "query_scores_2")
        self.assertEqual(read_json(scored / "summary.json")["by_agent"]["A"]["component_coverage"]["mean"], .5)

    def test_changed_queries_and_stale_query_ratings_rejected(self):
        output = query_checks(self.manifest, self.gold, self.queries, self.root / "query_checks")
        rows = read_csv(output / "ratings.csv")
        queries = rows[0]["queries"]
        rows[0]["queries"] = '["other question"]'
        write_csv(output / "ratings.csv", list(rows[0]), rows)
        with self.assertRaisesRegex(ValueError, "Readonly"):
            score_query_checks(output, output / "ratings.csv", self.root / "bad")
        rows[0]["queries"] = queries
        rows[0]["case_sha256"] = "changed"
        write_csv(output / "ratings.csv", list(rows[0]), rows)
        with self.assertRaisesRegex(ValueError, "changed query"):
            score_query_checks(output, output / "ratings.csv", self.root / "bad")
        plans = read_json(self.queries / "document.json")
        plans["measurement"]["plans"]["A"]["queries"] = ["new"]
        write_json(self.queries / "document.json", plans)
        with self.assertRaisesRegex(ValueError, "changed after freezing"):
            query_checks(self.manifest, self.gold, self.queries, self.root / "other")

    def test_representation_checks_actual_chunks_without_embeddings(self):
        chunks = [{"id": "chunk", "text": "The population contains 42 participants.",
                   "metadata": {"page": 1, "source_file": "text.txt", "content_type": "narrative"}}]
        output = representation_checks(self.manifest, self.gold, self.root / "representation",
                                       chunk_loader=lambda *_: chunks)
        summary = read_json(output / "summary.json")
        self.assertEqual(summary["narrative_literal_mismatches"], 0)
        self.assertEqual(summary["possible_gold_string_losses"], 0)
        self.assertIn("not evidence recall", summary["limitation"])

    def test_representation_detects_lost_string_wrong_page_and_modified_source(self):
        chunks = [{"id": "chunk", "text": "Unrelated transcription", "metadata": {
                    "page": 9, "source_file": "text.txt", "content_type": "narrative"}}]
        output = representation_checks(self.manifest, self.gold, self.root / "representation",
                                       chunk_loader=lambda *_: chunks)
        summary = read_json(output / "summary.json")
        self.assertEqual(summary["possible_gold_string_losses"], 1)
        self.assertEqual(summary["invalid_pages"], 1)
        paper = Path(read_json(self.manifest)["documents"][0]["paper_dir"])
        (paper / "text.txt").write_text("Changed transcription")
        with self.assertRaisesRegex(ValueError, "artefact"):
            representation_checks(self.manifest, self.gold, self.root / "bad", chunk_loader=lambda *_: chunks)

    def test_audit_reports_disagreement_and_trace_gaps_without_claiming_support(self):
        output = audit_cases(self.manifest, self.run, self.root / "audit")
        row = read_csv(output / "cases.csv")[0]
        self.assertIn("disagreement", json.loads(row["scenarios"]))
        self.assertEqual(row["execution_state_coherent"], "True")
        self.assertEqual(row["excerpt_literal_at_declared_source"], "True")
        self.assertFalse(read_json(output / "summary.json")["rq3_fully_answered"])

    def test_audit_observes_invalid_null_and_unreadable_json(self):
        final = read_json(self.field / "field_final.json")
        final["final_value"] = None
        write_json(self.field / "field_final.json", final)
        output = audit_cases(self.manifest, self.run, self.root / "null")
        self.assertEqual(read_json(output / "summary.json")["invalid_execution_states"], 1)
        (self.field / "field_final.json").write_text("{invalid JSON")
        output = audit_cases(self.manifest, self.run, self.root / "bad_json")
        self.assertEqual(len(read_json(output / "summary.json")["invalid_json"]), 1)

    def test_audit_uses_canonical_extractor_final_values(self):
        for agent, value in (("a", 42), ("b", 43)):
            write_json(self.field / f"task_2{agent}_extractor_{agent}.json", {
                "fields": [{"field_name": "measurement", "status": "found", "final_value": value}]})
        output = audit_cases(self.manifest, self.run, self.root / "audit_canonical")
        scenarios = json.loads(read_csv(output / "cases.csv")[0]["scenarios"])
        self.assertIn("disagreement", scenarios)
        self.assertNotIn("missing_primary_value", scenarios)

    def test_legitimate_failed_state_is_coherent_but_not_completed(self):
        final = read_json(self.field / "field_final.json")
        final.update(status="failed", final_value=None, needs_human_review=True)
        write_json(self.field / "field_final.json", final)
        output = audit_cases(self.manifest, self.run, self.root / "failed_state")
        row = read_csv(output / "cases.csv")[0]
        self.assertEqual(row["execution_state_coherent"], "True")
        self.assertEqual(row["field_execution_completed"], "False")
        self.assertNotIn("invalid_output", json.loads(row["scenarios"]))

    def test_published_gold_scoring_is_value_only_and_reference_bound(self):
        annotations = self.root / "annotations"
        prepare_annotations(self.manifest, self.run, annotations, gold_path=self.gold, reference_scope="published_gold")
        rows = read_csv(annotations / "ratings.csv")
        self.assertTrue(all(row["gold_reference_value"] == "42" for row in rows))
        for row in rows:
            row["value_correct"] = "1" if row["extracted_value"] == "42" else "0"
        write_csv(annotations / "ratings.csv", list(rows[0]), rows)
        report = score(self.manifest, self.gold, self.run, annotations / "ratings.csv", self.root / "scores", bootstrap_samples=20)
        self.assertEqual(report["reference_scope"], "published_gold")
        self.assertEqual(report["sources"]["final"]["complete_accuracy_among_assessed"], 1)
        self.assertIsNone(report["sources"]["final"]["evidence_accuracy_among_assessed"])
        self.assertIsNone(report["sources"]["final"]["human_complete_accuracy_ci"]["ci95"])
        rows[0]["evidence_correct"] = "1"
        write_csv(annotations / "ratings.csv", list(rows[0]), rows)
        with self.assertRaisesRegex(ValueError, "cannot rate evidence"):
            score(self.manifest, self.gold, self.run, annotations / "ratings.csv", self.root / "bad")

    def test_changed_gold_or_primary_pdf_invalidates_old_annotations(self):
        annotations = self.root / "annotations"
        prepare_annotations(self.manifest, self.run, annotations, gold_path=self.gold, reference_scope="published_gold")
        rows = read_csv(self.gold)
        rows[0]["gold_value"] = "43"
        write_csv(self.gold, list(rows[0]), rows)
        with self.assertRaisesRegex(ValueError, "Gold reference changed"):
            score(self.manifest, self.gold, self.run, annotations / "ratings.csv", self.root / "bad")
        document = read_json(self.manifest)["documents"][0]
        Path(document["pdf"]).write_bytes(b"changed source")
        with self.assertRaisesRegex(ValueError, "Source PDF changed"):
            prepare_annotations(self.manifest, self.run, self.root / "other", gold_path=self.gold)

    def test_one_pdf_guard_rejects_multi_document_manifest(self):
        manifest = read_json(self.manifest)
        second = dict(manifest["documents"][0], document_id="second", source_sha256="another")
        manifest["documents"].append(second)
        write_json(self.manifest, manifest)
        with self.assertRaisesRegex(ValueError, "one PDF"):
            audit_cases(self.manifest, self.run, self.root / "bad")


class GoldProxyTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.manifest, self.gold, self.queries, self.run, self.field = fixture(self.root)

    def replay(self, text):
        class Retriever:
            def __init__(self, **kwargs):
                pass
            def retrieve_multi(self, *args, **kwargs):
                return [{"id": "seed", "text": text, "metadata": {"page": 1}}] if text else []
        output = self.root / "retrieval"
        run_retrieval(self.manifest, self.queries, output, top_k=3, modes=("hybrid",), retriever_factory=Retriever)
        return output

    def test_literal_hit_does_not_claim_semantic_evidence(self):
        output = score_retrieval_gold(self.manifest, self.gold, self.replay("A cited study used 42 people."),
                                      self.root / "proxy", ks=(1, 3))
        summary = read_json(output / "summary.json")
        self.assertEqual(summary["by_mode"]["hybrid"]["gold_string_hit_at_1"], 1)
        self.assertFalse(summary["rq1_fully_answered"])
        self.assertIn("cited study", summary["limitation"])

    def test_absent_ranking_scores_zero_but_not_reported_is_excluded(self):
        replay = self.replay("")
        output = score_retrieval_gold(self.manifest, self.gold, replay, self.root / "proxy", ks=(1,))
        self.assertEqual(read_json(output / "summary.json")["by_mode"]["hybrid"]["gold_string_hit_at_1"], 0)
        rows = read_csv(self.gold)
        rows[0].update(gold_status="not_reported", gold_value="")
        write_csv(self.gold, list(rows[0]), rows)
        output = score_retrieval_gold(self.manifest, self.gold, replay, self.root / "absent", ks=(1,))
        summary = read_json(output / "summary.json")["by_mode"]["hybrid"]
        self.assertEqual(summary["eligible_units"], 0)
        self.assertIsNone(summary["gold_string_hit_at_1"])

    def test_numeric_boundaries_and_whole_reference_not_guessed_components(self):
        self.assertFalse(literal_present("42", "142 people"))
        self.assertFalse(literal_present("42", "42.5 people"))
        self.assertFalse(literal_present("42", "42,000 people"))
        self.assertFalse(literal_present("2020", "20201"))
        self.assertFalse(literal_present("A population of 42 people", "42"))
        self.assertTrue(literal_present("12–18", "range 12-18 years"))

    def test_ingestion_gold_preserves_unavailable_as_unknown(self):
        from evaluation.ingestion import OBSERVATION_COLUMNS
        manifest = read_json(self.manifest)
        document = manifest["documents"][0]
        results = self.root / "ingestion"
        artifact = results / "result.json"
        write_json(artifact, {"value": "42"})
        record = {"document_id": document["document_id"], "source_sha256": document["source_sha256"],
            "task": "metadata", "strategy": "heuristic", "status": "completed", "effective_method": "native",
            "artifact": "result.json", "artifact_sha256": file_digest(artifact)}
        records_path = results / "results.jsonl"
        records_path.write_text(json.dumps(record) + "\n")
        metadata = {"version": 1, "manifest": manifest, "manifest_sha256": digest(manifest), "tasks": ["metadata"],
            "strategies": ["heuristic"], "include_combined": False, "status": "completed", "results_sha256": file_digest(records_path)}
        write_json(results / "metadata.json", metadata)
        output = score_ingestion_gold(self.manifest, self.gold, results, self.root / "proxy")
        self.assertEqual(read_json(output / "summary.json")["groups"][0]["literal_matches"], 1)
        record.update(status="unavailable", artifact="", artifact_sha256="")
        records_path.write_text(json.dumps(record) + "\n")
        metadata.update(status="completed_with_unavailable_methods", results_sha256=file_digest(records_path))
        write_json(results / "metadata.json", metadata)
        output = score_ingestion_gold(self.manifest, self.gold, results, self.root / "unknown")
        self.assertEqual(read_csv(output / "records.csv")[0]["gold_string_present"], "")


class AggregationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def scored(self, identifier, label, final_value=42, model="example"):
        root = self.root / (identifier + "_" + label)
        manifest, gold, queries, run, field = fixture(root, identifier, final_value)
        document = read_json(manifest)["documents"][0]
        if label in {"single_a", "dual"}:
            write_json(run / "run_config.json", {"configuration": label, "model": model, "base_url": "local",
                "environment": {"EXTRACTION_EXTRACTOR_MODE": label}, "code": {"pipeline": "fixed"},
                "packages": {"python": "fixed"}, "models": {"example": "fixed"},
                "documents": [{"document_id": identifier, "source_sha256": document["source_sha256"],
                               "query_sha256": "queries_" + identifier, "indexed_evidence": {"generation": "fixed"}}]})
        annotations = root / "annotations"
        prepare_annotations(manifest, run, annotations, gold_path=gold, reference_scope="published_gold")
        rows = read_csv(annotations / "ratings.csv")
        for row in rows:
            row["value_correct"] = "1" if row["extracted_value"] == "42" else "0"
        write_csv(annotations / "ratings.csv", list(rows[0]), rows)
        score(manifest, gold, run, annotations / "ratings.csv", root / "scores", label=label, bootstrap_samples=20)
        return root / "scores"

    def test_pool_records_and_bootstrap_documents_not_document_means(self):
        first = self.scored("one", "reference")
        second = self.scored("two", "reference", 43)
        output = aggregate_scores([first, second], self.root / "aggregate", bootstrap_samples=50)
        summary = read_json(output / "summary.json")
        self.assertEqual(summary["documents_expected"], 2)
        self.assertEqual(summary["sources"]["final"]["complete_accuracy_among_assessed"], .5)
        self.assertEqual(len(read_json(output / "records.json")), 6)
        self.assertIsNotNone(summary["sources"]["final"]["human_complete_accuracy_ci"]["ci95"])

    def test_duplicate_pdf_modified_records_or_mixed_condition_rejected(self):
        first = self.scored("one", "reference")
        with self.assertRaisesRegex(ValueError, "repeated"):
            aggregate_scores([first, first], self.root / "bad")
        second = self.scored("two", "another_condition")
        with self.assertRaisesRegex(ValueError, "same schema"):
            aggregate_scores([first, second], self.root / "bad")
        write_json(first / "records.json", [])
        with self.assertRaisesRegex(ValueError, "records changed"):
            aggregate_scores([first], self.root / "bad")

    def test_aggregated_single_dual_comparison_keeps_verified_controls(self):
        single = aggregate_scores([self.scored("one", "single_a", 43), self.scored("two", "single_a")],
                                  self.root / "single", bootstrap_samples=20)
        dual = aggregate_scores([self.scored("one", "dual"), self.scored("two", "dual")],
                                self.root / "dual", bootstrap_samples=20)
        comparison = compare_experiments([single, dual], self.root / "comparison", bootstrap_samples=20)
        result = comparison["comparisons"][0]
        self.assertTrue(result["shared_controls_verified"])
        self.assertEqual(result["corrected"], 1)
        self.assertEqual(result["paired_assessed"], 2)

    def test_aggregation_rejects_changed_model_between_pdfs(self):
        first = self.scored("one", "dual")
        second = self.scored("two", "dual", model="another")
        with self.assertRaisesRegex(ValueError, "differ in model"):
            aggregate_scores([first, second], self.root / "bad")


if __name__ == "__main__":
    unittest.main()
