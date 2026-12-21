"""
Tests for scoring denominators and source identities using synthetic data.
"""

import csv
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from evaluation.scoring import (
    compare_experiments, document_bootstrap, load_records, normalise,
    prepare_annotations, score,
)


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")


def write_csv(path, rows, columns=None):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


class ScoringTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name)
        self.schema = {"schema_name": "Generic", "version": "1", "model": "test", "fields": [
            {"field_name": "attribute", "description": "A reported attribute."},
            {"field_name": "quantity", "description": "A reported quantity."},
        ]}
        schema_hash = hashlib.sha256(json.dumps(self.schema, sort_keys=True,
            separators=(",", ":"), ensure_ascii=False).encode()).hexdigest()
        self.manifest = self.base / "manifest.json"
        dump(self.manifest, {"version": 1, "schema": self.schema, "schema_sha256": schema_hash,
            "documents": [{"document_id": "doc-1", "source_sha256": "fingerprint-1", "pdf": "p1.pdf", "paper_dir": "p1"},
                          {"document_id": "doc-2", "source_sha256": "fingerprint-2", "pdf": "p2.pdf", "paper_dir": "p2"}]})
        self.run = self.base / "run"
        dump(self.run / "schema_used.json", self.schema)
        self.folder = self.run / "arbitrary-output-folder"
        dump(self.folder / "source_document.json", {"source_sha256": "fingerprint-1", "execution_status": "completed"})
        self.add_field("attribute", "Mixed Value", "Mixed Value", "Mixed Value", flagged=False)
        self.add_field("quantity", "1,000", "1000", "1000", flagged=True)
        self.gold = self.base / "gold.csv"
        self.gold_rows = [{"document_id": doc, "field_name": field, "gold_status": "present",
                           "gold_value": "Mixed Value" if field == "attribute" else "1000",
                           "accepted_values": "[]", "notes": ""}
                          for doc in ("doc-1", "doc-2") for field in ("attribute", "quantity")]
        write_csv(self.gold, self.gold_rows)

    def add_field(self, field, a, b, final, flagged=False, status="found"):
        folder = self.folder / "fields" / field
        for source, value in (("a", a), ("b", b)):
            filename = "task_2a_extractor_a.json" if source == "a" else "task_2b_extractor_b.json"
            dump(folder / filename, {"fields": [{"field_name": field, "final_value": value,
                "status": status, "evidence_excerpt": "Source passage", "location": {"page": 2}}]})
            dump(folder / f"fallback_decision_{source}.json", {"triggered": source == "b" and field == "quantity"})
        dump(folder / "field_final.json", {"field_name": field, "final_value": final,
             "status": status, "needs_human_review": flagged, "selected_source": "B",
             "evidence_excerpt": "Source passage", "location": {"page": 2}})

    def set_constraints(self, field, constraints):
        for definition in self.schema["fields"]:
            if definition["field_name"] == field:
                definition["validation_constraints"] = constraints
        manifest = json.loads(self.manifest.read_text())
        manifest["schema"] = self.schema
        manifest["schema_sha256"] = hashlib.sha256(json.dumps(self.schema, sort_keys=True,
            separators=(",", ":"), ensure_ascii=False).encode()).hexdigest()
        dump(self.manifest, manifest)
        dump(self.run / "schema_used.json", self.schema)

    def annotations(self):
        directory = self.base / "annotations"
        result = prepare_annotations(self.manifest, self.run, directory)
        path = Path(result["ratings"])
        with path.open(newline="", encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
        return path, rows

    def test_identity_not_folder_and_missing_outputs(self):
        records, _ = load_records(self.manifest, self.run)
        self.assertEqual(len(records), 12)
        self.assertTrue(all(r["available"] for r in records if r["document_id"] == "doc-1"))
        self.assertTrue(all(not r["available"] for r in records if r["document_id"] == "doc-2"))

    def test_annotation_template_does_not_judge_or_overwrite(self):
        path, rows = self.annotations()
        self.assertEqual(len(rows), 12)
        self.assertTrue(all(r["value_correct"] == "" for r in rows))
        with self.assertRaisesRegex(ValueError, "already exist"):
            prepare_annotations(self.manifest, self.run, path.parent)

    def test_duplicate_source_and_schema_mismatch_rejected(self):
        dump(self.run / "another" / "source_document.json", {"source_sha256": "fingerprint-1"})
        with self.assertRaisesRegex(ValueError, "Duplicate output source"):
            load_records(self.manifest, self.run)
        (self.run / "another" / "source_document.json").unlink()
        dump(self.run / "schema_used.json", {**self.schema, "version": "changed"})
        with self.assertRaisesRegex(ValueError, "schema differs"):
            load_records(self.manifest, self.run)

    def test_blank_ratings_never_claim_accuracy(self):
        result = score(self.manifest, self.gold, self.run, None, self.base / "scores", bootstrap_samples=20)
        final = result["sources"]["final"]
        self.assertEqual(final["expected"], 4)
        self.assertEqual(final["available"], 2)
        self.assertEqual(final["human_assessed"], 0)
        self.assertIsNone(final["complete_accuracy_among_assessed"])
        self.assertEqual(final["normalised_exact_among_gold_eligible"], 0.5)
        self.assertIsNone(result["human_review"]["precision"])

    def test_partial_scores_and_review_use_human_reference(self):
        path, rows = self.annotations()
        for row in rows:
            if row["document_id"] != "doc-1":
                continue
            row["value_correct"] = "1" if row["field_name"] == "attribute" else "0.5"
            row["evidence_correct"] = "1"
            row["location_correct"] = "1" if row["field_name"] == "attribute" else "0"
        write_csv(path, rows)
        result = score(self.manifest, self.gold, self.run, path, self.base / "scores", bootstrap_samples=20)
        final = result["sources"]["final"]
        self.assertEqual(final["human_assessed"], 2)
        self.assertEqual(final["complete_accuracy_among_assessed"], 0.5)
        self.assertEqual(final["partial_credit_among_assessed"], 0.75)
        self.assertEqual(final["human_assessment_coverage"], 0.5)
        self.assertEqual(final["demonstrated_complete_success_over_gold_eligible"], 0.25)
        self.assertEqual(final["provenance_joint_correct_among_assessed"], 0.5)
        self.assertEqual(result["human_review"]["precision"], 1)
        self.assertEqual(result["human_review"]["recall"], 1)

    def test_pending_and_ambiguous_gold_not_silently_scored(self):
        rows = [dict(row) for row in self.gold_rows]
        rows[1].update(gold_status="ambiguous", gold_value="")
        rows[2].update(gold_status="", gold_value="")
        rows[3].update(gold_status="", gold_value="")
        write_csv(self.gold, rows)
        result = score(self.manifest, self.gold, self.run, None, self.base / "scores", bootstrap_samples=0)
        self.assertEqual(result["gold_eligible_pairs"], 1)
        self.assertEqual(result["sources"]["final"]["normalised_exact_among_gold_eligible"], 1)

    def test_exact_match_is_conservative_and_accepts_explicit_alternatives(self):
        self.assertEqual(normalise("  RANGE  5–7 "), normalise("range 5-7"))
        self.assertNotEqual(normalise("1,000"), normalise("1000"))
        self.assertNotEqual(normalise("drug-A"), normalise("drug A"))
        rows = [dict(row) for row in self.gold_rows]
        rows[1]["accepted_values"] = '["1,000"]'
        write_csv(self.gold, rows)
        result = score(self.manifest, self.gold, self.run, None, self.base / "scores", bootstrap_samples=0)
        self.assertEqual(result["sources"]["A"]["normalised_exact_matches"], 2)

    def test_not_found_is_not_proof_of_not_reported(self):
        rows = [dict(row) for row in self.gold_rows]
        rows[0].update(gold_status="not_reported", gold_value="")
        write_csv(self.gold, rows)
        self.add_field("attribute", None, None, None, status="not_found")
        result = score(self.manifest, self.gold, self.run, None, self.base / "scores", bootstrap_samples=0)
        self.assertEqual(result["sources"]["final"]["normalised_exact_matches"], 1)
        self.add_field("attribute", None, None, None, status="not_reported")
        result = score(self.manifest, self.gold, self.run, None, self.base / "scores2", bootstrap_samples=0)
        self.assertEqual(result["sources"]["final"]["normalised_exact_matches"], 2)

    def test_duplicate_annotations_and_stale_values_rejected(self):
        path, rows = self.annotations()
        write_csv(path, rows + [rows[0]])
        with self.assertRaisesRegex(ValueError, "duplicate ratings"):
            score(self.manifest, self.gold, self.run, path, self.base / "scores")
        rows[0]["extracted_value"] = "Different output"
        write_csv(path, rows)
        with self.assertRaisesRegex(ValueError, "different extracted value"):
            score(self.manifest, self.gold, self.run, path, self.base / "scores")

    def test_csv_newline_changes_preserve_ratings_but_content_changes_are_rejected(self):
        artifact = self.folder / "fields/attribute/task_2b_extractor_b.json"
        payload = json.loads(artifact.read_text())
        payload["fields"][0]["evidence_excerpt"] = "First line\n\nSecond line"
        dump(artifact, payload)
        path, rows = self.annotations()
        rated = next(r for r in rows if r["document_id"] == "doc-1" and r["field_name"] == "attribute" and r["source"] == "B")
        rated["value_correct"] = "1"
        for newline in ("\r\n", "\r"):
            rated["evidence_excerpt"] = "First line" + newline * 2 + "Second line"
            write_csv(path, rows)
            result = score(self.manifest, self.gold, self.run, path, self.base / "scores", bootstrap_samples=0)
            self.assertEqual(result["sources"]["B"]["human_assessed"], 1)
        rated["evidence_excerpt"] = "First line\r\n\r\nAltered line"
        write_csv(path, rows)
        with self.assertRaisesRegex(ValueError, "different evidence excerpt"):
            score(self.manifest, self.gold, self.run, path, self.base / "scores", bootstrap_samples=0)

    def test_duplicate_gold_rejected(self):
        write_csv(self.gold, self.gold_rows + [self.gold_rows[0]])
        with self.assertRaisesRegex(ValueError, "duplicate gold"):
            score(self.manifest, self.gold, self.run, None, self.base / "scores")

    def test_document_bootstrap_keeps_article_fields_together(self):
        rows = [{"document_id": "one", "value": 1} for _ in range(10)] + [{"document_id": "two", "value": 0}]
        result = document_bootstrap(rows, lambda sample: sum(r["value"] for r in sample) / len(sample), samples=300, seed=4)
        self.assertEqual(result["ci95"], [0, 1])
        self.assertEqual(result["documents"], 2)
        self.assertEqual(result, document_bootstrap(rows, lambda sample: sum(r["value"] for r in sample) / len(sample), samples=300, seed=4))

    def test_agreement_and_paired_adjudication_effect(self):
        path, rows = self.annotations()
        for row in rows:
            if row["document_id"] == "doc-1":
                row["value_correct"] = "0" if row["source"] in {"A", "B"} else "1"
        write_csv(path, rows)
        result = score(self.manifest, self.gold, self.run, path, self.base / "scores", bootstrap_samples=20)
        rq2 = result["rq2"]
        self.assertEqual(rq2["lexical_agreement_rate"], 0.5)
        self.assertEqual(rq2["false_agreement"], 1)
        self.assertEqual(rq2["corrected_A_errors"], 2)
        self.assertEqual(rq2["paired_complete_accuracy_difference_final_minus_A"]["estimate"], 1)
        self.assertEqual(result["fallback"]["agent_triggered"], 1)
        self.assertEqual(result["fallback"]["final_selected_fallback"], 0)

    def test_condition_comparison_pairs_only_judged_final(self):
        path, rows = self.annotations()
        for row in rows:
            if row["document_id"] == "doc-1" and row["source"] == "final":
                row["value_correct"] = "0"
        write_csv(path, rows)
        first = self.base / "first"
        score(self.manifest, self.gold, self.run, path, first, label="single", bootstrap_samples=0)
        for row in rows:
            if row["document_id"] == "doc-1" and row["source"] == "final":
                row["value_correct"] = "1"
        write_csv(path, rows)
        second = self.base / "second"
        score(self.manifest, self.gold, self.run, path, second, label="dual", bootstrap_samples=0)
        comparison = compare_experiments([first, second], self.base / "comparison", bootstrap_samples=0)
        result = comparison["comparisons"][0]
        self.assertEqual(result["paired_assessed"], 2)
        self.assertEqual(result["complete_accuracy_difference"]["estimate"], 1)
        self.assertEqual(result["corrected"], 2)
        self.assertFalse(result["shared_controls_verified"])

    def test_comparison_requires_verified_shared_controls(self):
        configuration = {"model": "model:tag", "base_url": "http://localhost:11434",
                         "configuration": "single_a", "environment": {"EXTRACTION_EXTRACTOR_MODE": "single_a", "OLLAMA_NUM_CTX": "16384"},
                         "code": {"generic.py": "digest"}, "packages": {"package": "1"},
                         "models": {"model:tag": "modeldigest"}, "documents": [
                             {"document_id": "doc-1", "source_sha256": "fingerprint-1", "query_sha256": "querydigest", "indexed_evidence": {"rag": "indexdigest"}}]}
        dump(self.run / "run_config.json", configuration)
        first = self.base / "first"
        score(self.manifest, self.gold, self.run, None, first, label="single", bootstrap_samples=0)
        configuration.update(configuration="dual", environment={"EXTRACTION_EXTRACTOR_MODE": "dual", "OLLAMA_NUM_CTX": "16384"})
        dump(self.run / "run_config.json", configuration)
        second = self.base / "second"
        score(self.manifest, self.gold, self.run, None, second, label="dual", bootstrap_samples=0)
        result = compare_experiments([first, second], self.base / "comparison", bootstrap_samples=0)
        self.assertTrue(result["comparisons"][0]["shared_controls_verified"])
        configuration["models"] = {"model:tag": "changed-modeldigest"}
        dump(self.run / "run_config.json", configuration)
        third = self.base / "third"
        score(self.manifest, self.gold, self.run, None, third, label="changed", bootstrap_samples=0)
        result = compare_experiments([first, third], self.base / "comparison2", bootstrap_samples=0)
        self.assertFalse(result["comparisons"][0]["shared_controls_verified"])
        self.assertIn("models", result["comparisons"][0]["control_differences"])

    def test_model_comparison_holds_queries_index_and_visual_model_fixed(self):
        configuration = {"model": "text-a:tag", "base_url": "http://localhost:11434",
            "configuration": "dual", "environment": {"EXTRACTION_EXTRACTOR_MODE": "dual",
                "OLLAMA_MODEL": "text-a:tag", "OLLAMA_VLM_MODEL": "visual:tag"},
            "code": {"generic.py": "digest"}, "packages": {"package": "1"},
            "models": {"text-a:tag": "digest-a", "visual:tag": "visual-digest"},
            "documents": [{"document_id": "doc-1", "source_sha256": "fingerprint-1",
                "query_sha256": "querydigest", "indexed_evidence": {"rag": "indexdigest"}}]}
        dump(self.run / "run_config.json", configuration)
        first = self.base / "model-a"
        score(self.manifest, self.gold, self.run, None, first, label="model-a", bootstrap_samples=0)
        configuration["model"] = "text-b:tag"
        configuration["environment"]["OLLAMA_MODEL"] = "text-b:tag"
        configuration["models"] = {"text-b:tag": "digest-b", "visual:tag": "visual-digest"}
        dump(self.run / "run_config.json", configuration)
        second = self.base / "model-b"
        score(self.manifest, self.gold, self.run, None, second, label="model-b", bootstrap_samples=0)
        result = compare_experiments([first, second], self.base / "models", bootstrap_samples=0)
        self.assertEqual(result["comparisons"][0]["comparison_type"], "model")
        self.assertTrue(result["comparisons"][0]["shared_controls_verified"])
        configuration["models"]["visual:tag"] = "changed-visual"
        dump(self.run / "run_config.json", configuration)
        changed = self.base / "model-changed"
        score(self.manifest, self.gold, self.run, None, changed, label="changed", bootstrap_samples=0)
        result = compare_experiments([first, changed], self.base / "models-changed", bootstrap_samples=0)
        self.assertFalse(result["comparisons"][0]["shared_controls_verified"])
        self.assertIn("models", result["comparisons"][0]["control_differences"])

    def test_full_model_comparison_allows_own_queries_but_not_changed_index(self):
        configuration = {"model": "text-a:tag", "base_url": "http://localhost:11434",
            "configuration": "dual", "environment": {"EXTRACTION_EXTRACTOR_MODE": "dual",
                "OLLAMA_MODEL": "text-a:tag", "OLLAMA_VLM_MODEL": "visual:tag"},
            "code": {"generic.py": "digest"}, "packages": {"package": "1"},
            "models": {"text-a:tag": "digest-a", "visual:tag": "visual-digest"},
            "documents": [{"document_id": "doc-1", "source_sha256": "fingerprint-1",
                "query_sha256": "querydigest", "indexed_evidence": {"rag": "indexdigest"}}]}
        configuration["planning_mode"] = "model_generated"
        dump(self.run / "run_config.json", configuration)
        first = self.base / "pipeline-a"
        score(self.manifest, self.gold, self.run, None, first, label="pipeline-a", bootstrap_samples=0)
        configuration["model"] = "text-b:tag"
        configuration["environment"]["OLLAMA_MODEL"] = "text-b:tag"
        configuration["models"] = {"text-b:tag": "digest-b", "visual:tag": "visual-digest"}
        configuration["documents"][0]["query_sha256"] = "own-queries-b"
        dump(self.run / "run_config.json", configuration)
        second = self.base / "pipeline-b"
        score(self.manifest, self.gold, self.run, None, second, label="pipeline-b", bootstrap_samples=0)
        comparison = compare_experiments([first, second], self.base / "pipelines", bootstrap_samples=0)["comparisons"][0]
        self.assertEqual(comparison["comparison_type"], "model_pipeline")
        self.assertTrue(comparison["queries_may_differ"])
        self.assertTrue(comparison["shared_controls_verified"])
        configuration["documents"][0]["indexed_evidence"] = {"rag": "changed-index"}
        dump(self.run / "run_config.json", configuration)
        third = self.base / "pipeline-index"
        score(self.manifest, self.gold, self.run, None, third, label="pipeline-index", bootstrap_samples=0)
        comparison = compare_experiments([first, third], self.base / "pipelines-index", bootstrap_samples=0)["comparisons"][0]
        self.assertFalse(comparison["shared_controls_verified"])
        self.assertIn("documents", comparison["control_differences"])
        configuration["documents"][0]["indexed_evidence"] = {"rag": "indexdigest"}
        configuration["planning_mode"] = "fixed_queries"
        dump(self.run / "run_config.json", configuration)
        fourth = self.base / "pipeline-mixed"
        score(self.manifest, self.gold, self.run, None, fourth, label="pipeline-mixed", bootstrap_samples=0)
        comparison = compare_experiments([first, fourth], self.base / "pipelines-mixed", bootstrap_samples=0)["comparisons"][0]
        self.assertFalse(comparison["shared_controls_verified"])
        self.assertTrue(any("query-planning protocols" in issue for issue in comparison["control_issues"]))

    def test_schema_integer_rejects_boolean_and_unrepaired_string(self):
        self.set_constraints("quantity", {"type": "integer", "required": True})
        for value in (True, "1000"):
            with self.subTest(value=value):
                self.add_field("quantity", value, value, value)
                records, _ = load_records(self.manifest, self.run)
                record = next(r for r in records if r["document_id"] == "doc-1" and r["field_name"] == "quantity" and r["source"] == "final")
                self.assertIs(record["schema_value_valid"], False)
                self.assertEqual(record["extracted_value"], value)
        result = score(self.manifest, self.gold, self.run, None, self.base / "scores", bootstrap_samples=0)
        self.assertEqual(result["sources"]["final"]["value_constraint_invalid"], 1)
        self.assertEqual(result["sources"]["final"]["normalised_exact_matches"], 1)
        self.add_field("quantity", 1000, 1000, 1000)
        result = score(self.manifest, self.gold, self.run, None, self.base / "valid", bootstrap_samples=0)
        self.assertEqual(result["sources"]["final"]["value_constraint_valid"], 2)

    def test_schema_enum_and_null_statuses(self):
        self.set_constraints("attribute", {"type": "string", "enum": ["permitted"]})
        records, _ = load_records(self.manifest, self.run)
        record = next(r for r in records if r["document_id"] == "doc-1" and r["field_name"] == "attribute" and r["source"] == "final")
        self.assertFalse(record["schema_value_valid"])
        self.add_field("attribute", None, None, None, status="not_reported")
        records, _ = load_records(self.manifest, self.run)
        for row in records:
            if row["field_name"] == "attribute":
                self.assertIsNone(row["schema_value_valid"])
        self.add_field("attribute", None, None, None, status="found")
        records, _ = load_records(self.manifest, self.run)
        record = next(r for r in records if r["document_id"] == "doc-1" and r["field_name"] == "attribute" and r["source"] == "final")
        self.assertFalse(record["schema_value_valid"])
        self.assertTrue(record["schema_value_errors"])

    def test_field_failures_marks_missing_output_as_technical_failure(self):
        dump(self.folder / "source_document.json", {"source_sha256": "fingerprint-1", "execution_status": "field_failures"})
        (self.folder / "fields" / "quantity" / "field_final.json").unlink()
        result = score(self.manifest, self.gold, self.run, None, self.base / "scores", bootstrap_samples=0)
        self.assertEqual(result["execution"]["documents_technical_failed"], 1)
        self.assertEqual(result["sources"]["final"]["technical_failed"], 1)
        self.assertEqual(result["sources"]["A"]["technical_failed"], 0)

    def test_human_error_categories_and_evaluation_fingerprint(self):
        path, rows = self.annotations()
        for row in rows:
            if row["document_id"] == "doc-1" and row["source"] == "final":
                row["value_correct"] = "0.5"
                row["error_category"] = "incomplete_scope" if row["field_name"] == "attribute" else ""
        write_csv(path, rows)
        result = score(self.manifest, self.gold, self.run, path, self.base / "scores", bootstrap_samples=17, seed=3)
        self.assertEqual(result["human_final_error_categories"]["counts"], {"incomplete_scope": 1, "unspecified": 1})
        self.assertEqual(result["_evaluation"]["bootstrap_seed"], 3)
        self.assertEqual(result["_evaluation"]["bootstrap_samples"], 17)
        self.assertEqual(len(result["_evaluation"]["code_sha256"]["evaluation/scoring.py"]), 64)

    def test_review_flag_is_needed_when_value_correct_but_evidence_wrong(self):
        path, rows = self.annotations()
        for row in rows:
            if row["document_id"] == "doc-1" and row["source"] == "final":
                row["value_correct"] = "1"
                row["evidence_correct"] = "0" if row["field_name"] == "quantity" else "1"
                row["location_correct"] = "1"
        write_csv(path, rows)
        result = score(self.manifest, self.gold, self.run, path, self.base / "scores", bootstrap_samples=0)
        self.assertEqual(result["human_review"]["true_positive"], 1)
        self.assertEqual(result["human_review"]["false_positive"], 0)
        self.assertEqual(result["human_review"]["precision"], 1)
        self.assertEqual(result["human_review_value_only"]["true_positive"], 0)
        self.assertEqual(result["human_review_value_only"]["false_positive"], 1)

    def test_composite_review_does_not_treat_partial_ratings_as_negatives(self):
        path, rows = self.annotations()
        for row in rows:
            if row["document_id"] == "doc-1" and row["source"] == "final":
                row["value_correct"] = "1"
        write_csv(path, rows)
        result = score(self.manifest, self.gold, self.run, path, self.base / "scores", bootstrap_samples=0)
        self.assertEqual(result["human_review"]["human_assessed_with_flag"], 0)
        self.assertEqual(result["human_review"]["human_reference_unassessed_with_flag"], 2)
        self.assertEqual(result["human_review_value_only"]["human_assessed_with_flag"], 2)

    def test_recovery_comparison_checks_actual_flags_and_other_controls(self):
        flags = ("EXTRACTION_ENABLE_FALLBACK", "EXTRACTION_ENABLE_DEEP_SCAN", "EXTRACTION_ENABLE_VLM")
        configuration = {"model": "model:tag", "base_url": "http://localhost:11434",
                         "configuration": "dual", "environment": {"EXTRACTION_EXTRACTOR_MODE": "dual", "OLLAMA_NUM_CTX": "16384", **{flag: "1" for flag in flags}},
                         "code": {"generic.py": "digest"}, "packages": {"package": "1"},
                         "models": {"model:tag": "modeldigest"}, "documents": [
                             {"document_id": "doc-1", "source_sha256": "fingerprint-1", "query_sha256": "querydigest", "indexed_evidence": {"rag": "indexdigest"}}]}
        dump(self.run / "run_config.json", configuration)
        first = self.base / "dual"
        score(self.manifest, self.gold, self.run, None, first, label="dual", bootstrap_samples=0)
        disabled = {"EXTRACTION_EXTRACTOR_MODE": "dual", "OLLAMA_NUM_CTX": "16384", **{flag: "0" for flag in flags}}
        configuration.update(configuration="dual_no_recovery", environment=disabled)
        dump(self.run / "run_config.json", configuration)
        second = self.base / "no_recovery"
        score(self.manifest, self.gold, self.run, None, second, label="no_recovery", bootstrap_samples=0)
        comparison = compare_experiments([first, second], self.base / "comparison", bootstrap_samples=0)["comparisons"][0]
        self.assertTrue(comparison["shared_controls_verified"])
        self.assertEqual(comparison["comparison_type"], "recovery")
        missing_flag = {k: v for k, v in disabled.items() if k != flags[0]}
        bad_controls = [missing_flag, {**disabled, flags[0]: "1"},
                        {**disabled, "EXTRACTION_EXTRACTOR_MODE": "single_a"},
                        {**disabled, "OLLAMA_NUM_CTX": "8192"}]
        for index, environment in enumerate(bad_controls):
            with self.subTest(environment=environment):
                configuration["environment"] = environment
                dump(self.run / "run_config.json", configuration)
                condition = self.base / f"bad_condition_{index}"
                score(self.manifest, self.gold, self.run, None, condition, label="no_recovery", bootstrap_samples=0)
                result = compare_experiments([first, condition], self.base / f"bad_comparison_{index}", bootstrap_samples=0)["comparisons"][0]
                self.assertFalse(result["shared_controls_verified"])
                self.assertTrue(result["control_issues"])

    def test_artifact_binding_detects_changed_supporting_context(self):
        ratings, _ = self.annotations()
        artifact = self.folder / "fields" / "attribute" / "field_final.json"
        payload = json.loads(artifact.read_text())
        payload["supporting_evidence"] = [{"verbatim": "Different context with identical displayed excerpt."}]
        dump(artifact, payload)
        with self.assertRaisesRegex(ValueError, "different authoritative artifact"):
            score(self.manifest, self.gold, self.run, ratings, self.base / "scores")

    def test_generated_ratings_hash_column_cannot_be_removed(self):
        path, rows = self.annotations()
        for row in rows:
            del row["artifact_sha256"]
        write_csv(path, rows)
        with self.assertRaisesRegex(ValueError, "require the readonly artifact_sha256"):
            score(self.manifest, self.gold, self.run, path, self.base / "scores")

    def test_recorded_final_response_digest_rejects_mutation(self):
        path = self.folder / "final_response.json"
        dump(path, {"final_fields": []})
        dump(self.folder / "source_document.json", {"source_sha256": "fingerprint-1",
             "execution_status": "completed", "final_response_sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
        dump(path, {"final_fields": [], "metadata": "altered"})
        with self.assertRaisesRegex(ValueError, "Final response changed"):
            load_records(self.manifest, self.run)


if __name__ == "__main__":
    unittest.main()
