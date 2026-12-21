"""Offline tests for failed-field selection and preservation; no LLM or HTTP calls are made."""
from __future__ import annotations

from copy import deepcopy
import csv
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest import mock


RUNNER = Path(__file__).resolve().parents[1] / "retomar.py"
SPEC = importlib.util.spec_from_file_location("retomar_under_test", RUNNER)
retry = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(retry)


class ModelValue(dict):
    def __getattr__(self, name):
        return self.get(name)


class JsonModel:
    @staticmethod
    def model_validate(value):
        return ModelValue(deepcopy(value))


class RetryTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.output = self.root / "retry"
        self.markers = self.output / "retoma_checkpoints"
        self.http = mock.patch.object(
            retry.urllib.request, "urlopen", side_effect=AssertionError("HTTP forbidden in offline tests")
        )
        self.http.start()
        self.addCleanup(self.http.stop)

    def checkpoint(self, name="age", index=2, status="failed", value=None):
        folder = self.output / "fields" / f"{index:03d}_{name}"
        field = ModelValue(field_name=name, status=status, final_value=value)
        retry.write(folder / "field_final.json", field)
        # A QA failure does not mark the field as an execution failure to retry.
        retry.write(folder / "task_4_quality.json", {"overall_passed": False, "checks": []})
        return folder, field

    def kwargs(self, name="age", index=2):
        return {"field": SimpleNamespace(field_name=name), "field_index": index, "output_dir": self.output}

    def pipeline(self, original):
        return SimpleNamespace(
            _run_single_field=original,
            _slugify_field_name=lambda value: value,
            AdjudicationFieldOutput=JsonModel,
            QAOutput=JsonModel,
        )

    def test_preserves_success_even_when_quality_failed(self):
        folder, field = self.checkpoint("year", 1, "found", 2021)
        retry.write(folder / "task_2a_evidence_packet.json", {"fields": ["saved A"]})
        original = mock.Mock(side_effect=AssertionError("A successful field must never execute"))
        pipeline = self.pipeline(original)
        before = {p.name: retry.digest(p) for p in folder.iterdir()}
        retry.install_failed_only(pipeline, {"age"}, self.markers)
        result, evidence, quality, timing = pipeline._run_single_field(**self.kwargs("year", 1))
        self.assertEqual(result, field)
        self.assertFalse(quality["overall_passed"])
        self.assertEqual(evidence["A"], {"fields": ["saved A"]})
        self.assertEqual(timing["total"]["status"], "preserved_historical_checkpoint")
        self.assertEqual(before, {p.name: retry.digest(p) for p in folder.iterdir()})
        original.assert_not_called()

    def test_selected_field_executes_once_then_reuses_completed_marker(self):
        folder, _ = self.checkpoint()
        result = (ModelValue(field_name="age", status="found", final_value="37--73"), {}, {}, {})

        def execute(**kwargs):
            retry.write(folder / "field_final.json", result[0])
            return result

        original = mock.Mock(side_effect=execute)
        pipeline = self.pipeline(original)
        retry.install_failed_only(pipeline, {"age"}, self.markers)
        self.assertEqual(pipeline._run_single_field(**self.kwargs()), result)
        second = pipeline._run_single_field(**self.kwargs())
        self.assertEqual(second[0], result[0])
        self.assertEqual(second[3]["total"]["status"], "preserved_retry_checkpoint")
        self.assertEqual(original.call_count, 1)

    def test_completed_failed_outcome_is_not_implicitly_retried(self):
        folder, field = self.checkpoint()

        def execute(**kwargs):
            retry.write(folder / "field_final.json", field)
            return field, {}, {}, {}

        original = mock.Mock(side_effect=execute)
        pipeline = self.pipeline(original)
        retry.install_failed_only(pipeline, {"age"}, self.markers)
        with self.assertRaises(RuntimeError):
            pipeline._run_single_field(**self.kwargs())
        with self.assertRaises(RuntimeError):
            pipeline._run_single_field(**self.kwargs())
        self.assertEqual(original.call_count, 1)

    def test_completed_checkpoint_tampering_is_rejected(self):
        folder, field = self.checkpoint(status="found", value=60)
        original = mock.Mock(return_value=(field, {}, {}, {}))
        pipeline = self.pipeline(original)
        retry.install_failed_only(pipeline, {"age"}, self.markers)
        pipeline._run_single_field(**self.kwargs())
        retry.write(folder / "field_final.json", {**field, "final_value": "modified"})
        with self.assertRaisesRegex(ValueError, "checkpoint retomado mudou"):
            pipeline._run_single_field(**self.kwargs())
        self.assertEqual(original.call_count, 1)

    def test_recorded_processing_exception_is_not_repeated_after_resume(self):
        folder, field = self.checkpoint()
        original = mock.Mock(side_effect=RuntimeError("recorded failure"))
        pipeline = self.pipeline(original)
        retry.install_failed_only(pipeline, {"age"}, self.markers)
        with self.assertRaisesRegex(RuntimeError, "recorded failure"):
            pipeline._run_single_field(**self.kwargs())
        # The pipeline catches this exception and stores a failed-field result.
        retry.write(folder / "field_final.json", {**field, "rationale": "Field processing failed"})
        with self.assertRaises(RuntimeError):
            pipeline._run_single_field(**self.kwargs())
        self.assertEqual(original.call_count, 1)

    def test_interrupted_incomplete_field_can_resume_without_repeating_successes(self):
        folder, field = self.checkpoint()
        calls = []

        def execute(**kwargs):
            calls.append(kwargs["field"].field_name)
            if len(calls) == 1:
                raise KeyboardInterrupt()
            retry.write(folder / "field_final.json", {**field, "status": "found", "final_value": 60})
            return ModelValue({**field, "status": "found", "final_value": 60}), {}, {}, {}

        pipeline = self.pipeline(execute)
        retry.install_failed_only(pipeline, {"age"}, self.markers)
        with self.assertRaises(KeyboardInterrupt):
            pipeline._run_single_field(**self.kwargs())
        result = pipeline._run_single_field(**self.kwargs())
        self.assertEqual(result[0]["final_value"], 60)
        self.assertEqual(calls, ["age", "age"])

    def test_preserved_hashes_detect_changes_in_copy_or_original(self):
        source = self.root / "original"
        relative = Path("fields/001_year/field_final.json")
        field = {"field_name": "year", "status": "found", "final_value": 2021}
        retry.write(source / relative, field)
        retry.write(source / "final_response.json", {"final_fields": [field]})
        retry.write(self.output / relative, field)
        job = {"output_dir": "original", "source_final_sha256": retry.digest(source / "final_response.json"),
               "failed_fields": ["age"],
               "preserved_fields": {"year": {"path": str(relative), "sha256": retry.digest(source / relative)}}}
        retry.assert_preserved(self.root, self.output, job)
        retry.write(self.output / relative, {**field, "final_value": 2022})
        with self.assertRaisesRegex(ValueError, "preservado foi alterado"):
            retry.assert_preserved(self.root, self.output, job)
        retry.write(self.output / relative, field)
        retry.write(source / "final_response.json", {"final_fields": []})
        with self.assertRaisesRegex(ValueError, "original foi alterado"):
            retry.assert_preserved(self.root, self.output, job)

    def test_retry_marker_preflight_detects_tampering_before_field_processing(self):
        folder, field = self.checkpoint(status="found", value="37--73")
        retry.write(self.markers / "age.json", {
            "outcome": "returned", "checkpoint": str((folder / "field_final.json").relative_to(self.output)),
            "sha256": retry.digest(folder / "field_final.json")})
        retry.validate_retry_markers(self.output, {"age"})
        retry.write(folder / "field_final.json", {**field, "final_value": "modified"})
        with self.assertRaisesRegex(ValueError, "checkpoint retomado mudou"):
            retry.validate_retry_markers(self.output, {"age"})

    def test_verification_selects_execution_failures_not_failed_quality(self):
        source = self.root / "original"
        paper = self.root / "paper"
        retry.write(self.root / "schema.json", {"fields": [
            {"field_name": f"failed_{n}"} for n in range(15)
        ] + [{"field_name": "good"}]})
        paper.mkdir()
        (paper / "text.txt").write_text("Retained narrative")
        (self.root / "paper.pdf").write_bytes(b"Frozen PDF identity")
        crew = self.root / "agents/crew_pipeline.py"
        crew.parent.mkdir()
        crew.write_text("def _expand_adjudication_decision(selected):\n" + retry.OLD_COMPLETENESS + "\n    return selected_completeness\n")
        fields = [{"field_name": f"failed_{n}", "status": "failed", "final_value": None}
                  for n in range(15)] + [{"field_name": "good", "status": "found", "final_value": 2021}]
        for index, field in enumerate(fields, 1):
            folder = source / "fields" / f"{index:03d}_{field['field_name']}"
            retry.write(folder / "field_final.json", field)
            retry.write(folder / "task_4_quality.json", {"overall_passed": False})
        final = {"final_fields": fields, "failed_fields": [{"field_name": f["field_name"]}
                 for f in fields if f["status"] == "failed"], "quality_status": "failed",
                 "metadata": {"model": retry.MODEL, "schema_path": "/app/schema.json",
                              "paper_dir": "/app/paper", "source_path": "/app/paper.pdf",
                              "source_sha256": retry.digest(self.root / "paper.pdf")}}
        retry.write(source / "final_response.json", final)
        retry.write(source / "execution_contract.json", {"contract": {
            "source": {"text.txt": retry.digest(paper / "text.txt")},
            "code": {"agents/crew_pipeline.py": retry.digest(crew)},
            "pdf_sha256": retry.digest(self.root / "paper.pdf")}})
        cases = {"documents": [{"article": "sample_17", "output_dir": "original",
                                "failed_fields": [f"failed_{n}" for n in range(15)]}]}
        reader = retry.read

        def read_fixture(path):
            if Path(path) == retry.HERE / "falhas_historicas.json":
                return deepcopy(cases)
            return reader(path)

        with mock.patch.object(retry, "read", side_effect=read_fixture):
            jobs = retry.verify(self.root)
        self.assertEqual(len(jobs), 1)
        self.assertEqual(set(jobs[0]["preserved_fields"]), {"good"})
        self.assertNotIn("good", jobs[0]["failed_fields"])

    def summary_fixture(self):
        source = self.root / "original"
        retry.write(source / "final_response.json", {
            "final_fields": [{"field_name": "age", "status": "failed"}],
            "failed_fields": [{"field_name": "age", "error": "timeout"}]})
        retry.write(self.output / "sample_17/final_response.json", {
            "final_fields": [{"field_name": "age", "status": "found", "final_value": 60}]})
        retry.write(self.output / "sample_17/retoma_concluida.json", {})
        config = {"jobs": [{"article": "sample_17", "output_dir": "original", "failed_fields": ["age"]}]}
        retry.export_summary(self.root, self.output, config)
        path = self.output / "comparacao_original_retomado.csv"
        with path.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream, delimiter=";")
            rows = list(reader)
            headers = reader.fieldnames
        rows[0]["Nota (preencher)"] = "0.5"
        rows[0]["Justificação (opcional)"] = "Âmbito parcialmente correto."
        with path.open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, headers, delimiter=";")
            writer.writeheader()
            writer.writerows(rows)
        return config, path

    def test_export_preserves_filled_assessment_cells(self):
        config, path = self.summary_fixture()
        retry.export_summary(self.root, self.output, config)
        with path.open(encoding="utf-8-sig", newline="") as stream:
            row = next(csv.DictReader(stream, delimiter=";"))
        self.assertEqual(row["Nota (preencher)"], "0.5")
        self.assertEqual(row["Justificação (opcional)"], "Âmbito parcialmente correto.")

    def test_export_does_not_silently_transfer_grades_to_changed_values(self):
        config, path = self.summary_fixture()
        before = path.read_bytes()
        retry.write(self.output / "sample_17/final_response.json", {
            "final_fields": [{"field_name": "age", "status": "found", "final_value": 70}]})
        with self.assertRaises(ValueError):
            retry.export_summary(self.root, self.output, config)
        self.assertEqual(before, path.read_bytes())


class MissingResultRepairTests(unittest.TestCase):
    def source(self, assignment):
        return "def _expand_adjudication_decision(selected):\n" + assignment + "\n    return selected_completeness\n"

    def test_guard_handles_absent_unknown_and_available_results(self):
        fixed, changed = retry.repair_missing_result(self.source(retry.OLD_COMPLETENESS))
        self.assertTrue(changed)
        namespace = {"_safe_float": lambda v, minimum, maximum: max(minimum, min(maximum, float(v)))}
        exec(fixed, namespace)
        fn = namespace["_expand_adjudication_decision"]
        for selected, expected in [
            (None, 0.0),
            (SimpleNamespace(final_value=None, completeness_confidence=0.8), 0.0),
            (SimpleNamespace(final_value="answer", completeness_confidence=None), None),
            (SimpleNamespace(final_value="answer", completeness_confidence=0.8), 0.8),
            (SimpleNamespace(final_value="answer", completeness_confidence=1.7), 1.0),
        ]:
            with self.subTest(selected=selected):
                self.assertEqual(fn(selected), expected)

    def test_already_correct_guard_is_not_repatched(self):
        source = self.source(retry.NEW_COMPLETENESS)
        self.assertEqual(retry.repair_missing_result(source), (source, False))

    def test_unknown_code_version_is_rejected(self):
        with self.assertRaises(ValueError):
            retry.repair_missing_result("def other():\n    return 0\n")


if __name__ == "__main__":
    unittest.main()
