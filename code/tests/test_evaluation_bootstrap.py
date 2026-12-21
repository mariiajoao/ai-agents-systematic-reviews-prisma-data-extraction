"""
Tests for evaluation bootstrap without prior extraction outputs.
"""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from evaluation.bootstrap import bootstrap
from evaluation.common import digest, file_digest, read_json, write_json


class BootstrapTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        pdf = self.root / "document.pdf"
        pdf.write_bytes(b"generic document")
        schema = {"model": "text:test", "fields": [{"field_name": "measurement"}]}
        self.manifest = self.root / "manifest.json"
        write_json(self.manifest, {"version": 1, "schema": schema, "schema_sha256": digest(schema),
            "documents": [{"document_id": "document", "pdf": str(pdf),
                           "paper_dir": str(pdf.with_suffix("")), "source_sha256": file_digest(pdf)}]})
        self.output = self.root / "reference"
        self.commands = []
        for name, value in (("_model_identities", {"text:test": "text-digest", "visual:test": "visual-digest"}),
                            ("_code_identity", {"code.py": "code-digest"}), ("_package_identity", {"package": "1"}), ("_indexed_identity", {"index": "digest"})):
            patcher = patch("evaluation.bootstrap." + name, return_value=value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def call(self, fail=None, **kwargs):
        def stream(command, log, environment):
            self.commands.append((command, environment))
            if fail and command[2] == fail:
                return 1
            if command[2] == "agents.crew_pipeline":
                write_json(self.output / "document/final_response.json", {"final_fields": []})
            return 0
        def freeze(manifest, run, output):
            write_json(output / "queries_manifest.json", {"documents": [{"query_sha256": "generated-query"}]})
        with patch("evaluation.bootstrap._stream_command", side_effect=stream), patch("evaluation.bootstrap.freeze_queries", side_effect=freeze):
            return bootstrap(self.manifest, self.output, **kwargs)

    def test_starts_from_no_outputs_and_records_identity_without_gold(self):
        self.assertEqual(self.call(), self.output)
        self.assertEqual([c[0][2] for c in self.commands], ["ingestion_pipeline.run_ingestion_pipeline",
            "rag_pipeline.run_rag_pipeline", "agents.crew_pipeline"])
        self.assertFalse(any("gold" in arg for command, _ in self.commands for arg in command))
        self.assertEqual(read_json(self.output / "schema_used.json"), read_json(self.manifest)["schema"])
        config = read_json(self.output / "run_config.json")
        self.assertEqual(config["planning_mode"], "model_generated")
        self.assertEqual(config["documents"][0]["query_sha256"], "generated-query")
        self.assertEqual(config["documents"][0]["indexed_evidence"], {"index": "digest"})
        source = read_json(self.output / "document/source_document.json")
        self.assertEqual(source["execution_status"], "completed")
        self.assertEqual(source["final_response_sha256"], file_digest(self.output / "document/final_response.json"))

    def test_resume_requires_identical_contract_and_never_overwrites_another_run(self):
        self.call()
        with self.assertRaisesRegex(ValueError, "exists"):
            self.call()
        self.call(resume=True)
        with self.assertRaisesRegex(ValueError, "Cannot resume"):
            self.call(resume=True, model="other:test")

    def test_failed_stage_stops_and_records_failure(self):
        with self.assertRaisesRegex(ValueError, "ingestion failed"):
            self.call(fail="ingestion_pipeline.run_ingestion_pipeline")
        self.assertEqual(len(self.commands), 1)
        self.assertEqual(read_json(self.output / "document/source_document.json")["execution_status"], "ingestion_failed")

    def test_changed_source_is_rejected_before_running_pipeline(self):
        Path(read_json(self.manifest)["documents"][0]["pdf"]).write_bytes(b"changed document")
        with self.assertRaisesRegex(ValueError, "PDF changed"):
            self.call()
        self.assertFalse(self.output.exists())
        self.assertFalse(self.commands)
