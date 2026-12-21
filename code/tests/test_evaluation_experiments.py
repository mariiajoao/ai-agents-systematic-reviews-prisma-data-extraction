"""
Tests for experiment controls without running models or Docker.
"""

from __future__ import annotations

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from evaluation import experiments


class ExperimentTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.schema = {"model": "example:1", "fields": [{"field_name": "measurement"}]}
        self.manifest = {"version": 1, "schema": self.schema,
                         "schema_sha256": experiments._canonical_hash(self.schema), "documents": []}
        self.queries_dir = self.root / "queries"
        self.queries_dir.mkdir()
        self.query_documents = []
        self.add_document("document_one")
        self.manifest_path = self.root / "manifest.json"
        self.output = self.root / "outputs"
        self.calls = []
        self.publish_inputs()
        for name, return_value in (("_model_identities", {"example:1": "digest-text", "example-vision:1": "digest-vision"}),
                                   ("_code_identity", {"agents/crew_pipeline.py": "code-hash"}),
                                   ("_package_identity", {"pydantic": "version"})):
            patcher = patch.object(experiments, name, return_value=return_value)
            setattr(self, name + "_mock", patcher.start())
            self.addCleanup(patcher.stop)

    def add_document(self, document_id):
        pdf = self.root / (document_id + ".pdf")
        pdf.write_bytes(b"test document source " + document_id.encode())
        source_hash = experiments._file_hash(pdf)
        paper = self.root / document_id
        paper.mkdir()
        text = paper / "text.txt"
        text.write_text("=== Page 1 ===\nAn explicitly reported measurement.", encoding="utf-8")
        experiments._write_json(paper / "manifest.json", {
            "document": {"source_sha256": source_hash}, "status": {"text": "success"},
            "pipeline": {"artifact_inventory": {"text.txt": experiments._file_hash(text)}},
            "rag_pipeline": {"status": "indexed", "collection": "fixed-generation"}})
        self.manifest["documents"].append({"document_id": document_id, "pdf": str(pdf),
                                           "paper_dir": str(paper), "source_sha256": source_hash})
        plan = {"measurement": {"field_name": "measurement", "plans": {
            "A": {"queries": ["reported measurement"]}, "B": {"queries": ["measured result"]}}}}
        filename = document_id + ".json"
        experiments._write_json(self.queries_dir / filename, plan)
        self.query_documents.append({"document_id": document_id, "source_sha256": source_hash,
                                     "query_plans": filename, "query_sha256": experiments._canonical_hash(plan)})

    def publish_inputs(self):
        experiments._write_json(self.manifest_path, self.manifest)
        experiments._write_json(self.queries_dir / "queries_manifest.json", {
            "version": 1, "manifest_sha256": experiments._canonical_hash(self.manifest),
            "schema_sha256": self.manifest["schema_sha256"], "documents": self.query_documents})

    def successful_command(self, command, log_path, environment):
        self.calls.append((command, dict(environment)))
        output = Path(command[command.index("--output-dir") + 1])
        experiments._write_json(output / "final_response.json", {
            "final_fields": [{"field_name": "measurement", "status": "found", "final_value": "reported"}],
            "execution_status": "completed", "quality_status": "failed", "failed_fields": []})
        return 0

    def run(self, result=None):
        # Capture command output during unittest execution.
        with contextlib.redirect_stdout(io.StringIO()):
            return super().run(result)

    def test_single_and_dual_change_only_the_extractor_control(self):
        with patch.object(experiments, "_stream_command", side_effect=self.successful_command):
            for configuration in ("single_a", "dual"):
                result = experiments.run_experiment(self.manifest_path, self.queries_dir,
                                                     self.root / configuration, configuration=configuration)
                self.assertEqual(result[0]["status"], "completed")
        single, dual = self.calls
        self.assertEqual(single[0][single[0].index("--extractor-mode") + 1], "single_a")
        self.assertEqual(dual[0][dual[0].index("--extractor-mode") + 1], "dual")
        for name, expected in experiments.CONTROLLED_ENVIRONMENT.items():
            self.assertEqual(single[1][name], expected)
            self.assertEqual(dual[1][name], expected)
        self.assertEqual(single[0][single[0].index("--query-plans") + 1],
                         dual[0][dual[0].index("--query-plans") + 1])
        self.assertEqual(single[1]["OLLAMA_MODEL"], "example:1")

    def test_overall_recovery_ablation_keeps_dual_and_changes_only_recovery_flags(self):
        with patch.object(experiments, "_stream_command", side_effect=self.successful_command):
            for configuration in ("dual", "dual_no_recovery"):
                experiments.run_experiment(self.manifest_path, self.queries_dir,
                                           self.root / configuration, configuration=configuration)
        complete, no_recovery = self.calls
        for command, environment in (complete, no_recovery):
            self.assertEqual(command[command.index("--extractor-mode") + 1], "dual")
            self.assertEqual(command[command.index("--retrieval-mode") + 1], "hybrid")
            self.assertEqual(environment["EXTRACTION_EXTRACTOR_MODE"], "dual")
            for name in ("EXTRACTION_INCLUDE_HEADER", "EXTRACTION_ENABLE_ADAPTIVE_RETRIEVAL", "EXTRACTION_ENABLE_LLM_ADJUDICATOR"):
                self.assertEqual(environment[name], "1")
        differences = {name for name in complete[1] if complete[1][name] != no_recovery[1][name]}
        self.assertEqual(differences, set(experiments.RECOVERY_FLAGS))
        for name in experiments.RECOVERY_FLAGS:
            self.assertEqual(complete[1][name], "1")
            self.assertEqual(no_recovery[1][name], "0")
        self.assertEqual(complete[0][complete[0].index("--query-plans") + 1],
                         no_recovery[0][no_recovery[0].index("--query-plans") + 1])
        config = experiments._read_json(self.root / "dual_no_recovery" / "run_config.json")
        self.assertEqual(config["configuration"], "dual_no_recovery")
        self.assertEqual(config["environment"]["EXTRACTION_EXTRACTOR_MODE"], "dual")

    def test_no_recovery_dry_run_reports_controls_without_invalid_pipeline_mode(self):
        result = experiments.run_experiment(self.manifest_path, self.queries_dir, self.output,
                                           configuration="dual_no_recovery", dry_run=True)[0]
        self.assertEqual(result["recovery_controls"], {name: "0" for name in experiments.RECOVERY_FLAGS})
        self.assertEqual(result["command"][result["command"].index("--extractor-mode") + 1], "dual")
        self.assertFalse(self.output.exists())

    def test_quality_failure_does_not_become_execution_failure(self):
        with patch.object(experiments, "_stream_command", side_effect=self.successful_command):
            results = experiments.run_experiment(self.manifest_path, self.queries_dir, self.output)
        self.assertEqual(results[0]["status"], "completed")
        self.assertEqual(results[0]["quality_status"], "failed")
        self.assertEqual(experiments._read_json(self.output / "execution_summary.json")["failed_documents"], 0)

    def test_resume_reuses_complete_documents_and_refuses_changed_configuration(self):
        with patch.object(experiments, "_stream_command", side_effect=self.successful_command) as execute:
            experiments.run_experiment(self.manifest_path, self.queries_dir, self.output)
            result = experiments.run_experiment(self.manifest_path, self.queries_dir, self.output, resume=True)
            self.assertTrue(result[0]["reused"])
            self.assertEqual(execute.call_count, 1)
            with self.assertRaisesRegex(ValueError, "changed inputs"):
                experiments.run_experiment(self.manifest_path, self.queries_dir, self.output,
                                           configuration="dual", resume=True)
        with self.assertRaisesRegex(ValueError, "already exists"):
            experiments.run_experiment(self.manifest_path, self.queries_dir, self.output)

    def test_resume_refuses_changed_model_or_unverified_model(self):
        with patch.object(experiments, "_stream_command", side_effect=self.successful_command):
            experiments.run_experiment(self.manifest_path, self.queries_dir, self.output)
        self._model_identities_mock.return_value = {"example:1": "replacement-digest"}
        with self.assertRaisesRegex(ValueError, "changed inputs"):
            experiments.run_experiment(self.manifest_path, self.queries_dir, self.output, resume=True)
        self._model_identities_mock.return_value = {"example:1": None}
        with self.assertRaisesRegex(ValueError, "digests"):
            experiments.run_experiment(self.manifest_path, self.queries_dir, self.output, resume=True)

    def test_resume_refuses_modified_completed_outputs(self):
        with patch.object(experiments, "_stream_command", side_effect=self.successful_command):
            experiments.run_experiment(self.manifest_path, self.queries_dir, self.output)
        result_file = self.output / "document_one" / "final_response.json"
        payload = experiments._read_json(result_file)
        payload["final_fields"][0]["final_value"] = "edited after evaluation"
        experiments._write_json(result_file, payload)
        with self.assertRaisesRegex(ValueError, "Saved outputs changed"):
            experiments.run_experiment(self.manifest_path, self.queries_dir, self.output, resume=True)

    def test_dry_run_does_not_write_contact_ollama_or_execute(self):
        with patch.object(experiments, "_stream_command") as execute:
            results = experiments.run_experiment(self.manifest_path, self.queries_dir, self.output, dry_run=True)
        self.assertEqual(results[0]["status"], "dry_run")
        self.assertFalse(self.output.exists())
        self._model_identities_mock.assert_not_called()
        execute.assert_not_called()

    def test_changed_pdf_or_queries_are_rejected_before_execution(self):
        query_file = self.queries_dir / "document_one.json"
        original = query_file.read_text(encoding="utf-8")
        changed = json.loads(original)
        changed["measurement"]["plans"]["A"]["queries"] = ["another extraction question"]
        experiments._write_json(query_file, changed)
        with self.assertRaisesRegex(ValueError, "Frozen queries changed"):
            experiments.run_experiment(self.manifest_path, self.queries_dir, self.output)
        query_file.write_text(original, encoding="utf-8")
        Path(self.manifest["documents"][0]["pdf"]).write_bytes(b"different source")
        with self.assertRaisesRegex(ValueError, "PDF missing or changed"):
            experiments.run_experiment(self.manifest_path, self.queries_dir, self.output)
        self.assertFalse(self.output.exists())

    def test_changed_ingestion_artifacts_are_rejected(self):
        paper = Path(self.manifest["documents"][0]["paper_dir"])
        (paper / "text.txt").write_text("unverified new transcription", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "artefacts changed"):
            experiments.run_experiment(self.manifest_path, self.queries_dir, self.output)

    def test_failure_does_not_stop_other_documents(self):
        self.add_document("document_two")
        self.publish_inputs()

        def fail_first(command, log_path, environment):
            if "document_one" in str(log_path):
                return 1
            return self.successful_command(command, log_path, environment)

        with patch.object(experiments, "_stream_command", side_effect=fail_first):
            results = experiments.run_experiment(self.manifest_path, self.queries_dir, self.output)
        self.assertEqual([item["status"] for item in results], ["extraction_failed", "completed"])
        summary = experiments._read_json(self.output / "execution_summary.json")
        self.assertEqual(summary["failed_documents"], 1)

    def test_incoherent_null_field_is_an_execution_failure(self):
        def null_found(command, log_path, environment):
            self.successful_command(command, log_path, environment)
            output = Path(command[command.index("--output-dir") + 1])
            payload = experiments._read_json(output / "final_response.json")
            payload["final_fields"][0]["final_value"] = None
            experiments._write_json(output / "final_response.json", payload)
            return 0

        with patch.object(experiments, "_stream_command", side_effect=null_found):
            results = experiments.run_experiment(self.manifest_path, self.queries_dir, self.output)
        self.assertEqual(results[0]["status"], "field_failures")
        self.assertIn("Inconsistent extraction field states", results[0]["error"])


if __name__ == "__main__":
    unittest.main()
