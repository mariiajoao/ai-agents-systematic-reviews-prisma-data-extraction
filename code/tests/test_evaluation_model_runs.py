"""
Tests for model-specific output paths and compatibility with existing runs.
"""

import tempfile
import unittest
from pathlib import Path
from evaluation.common import write_json
from evaluation.model_runs import locate


class ModelRunTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.work = Path(temp.name)

    def test_model_names_select_separate_directories(self):
        label, path = locate(self.work, "text:small")
        self.assertEqual(label, "text_small")
        self.assertEqual(path, self.work / "models/text_small")
        self.assertNotEqual(path, locate(self.work, "text:large")[1])

    def test_legacy_reference_is_reused_only_for_its_model(self):
        write_json(self.work / "reference/bootstrap_contract.json", {"model": "text:small"})
        self.assertEqual(locate(self.work, "text:small")[1], self.work / "reference")
        self.assertEqual(locate(self.work, label="text_small")[1], self.work / "reference")
        self.assertEqual(locate(self.work, "text:large")[1], self.work / "models/text_large")
        self.assertEqual(locate(self.work, "text:small", "repeat")[1], self.work / "models/repeat")

    def test_label_collision_is_rejected_and_explicit_new_label_is_available(self):
        write_json(self.work / "models/text_small/bootstrap_contract.json", {"model": "text:small"})
        with self.assertRaisesRegex(ValueError, "another model"):
            locate(self.work, "text/small")
        self.assertEqual(locate(self.work, "text/small", "alternate")[1], self.work / "models/alternate")

    def test_unsafe_labels_are_rejected(self):
        with self.assertRaises(ValueError):
            locate(self.work, "text:small", "../other")
