"""
Tests for dataset identity and reference preparation.
"""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from evaluation.common import copy_gold, digest, file_digest, prepare, read_csv, read_json, write_csv, write_json


class PreparationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.pdfs = self.root / "papers"
        self.pdfs.mkdir()
        self.schema = self.root / "schema.json"
        write_json(self.schema, {"model": "test-model", "fields": [{"field_name": "measurement"}, {"field_name": "conclusion"}]})
        for i in range(4):
            (self.pdfs / f"document{i}.PDF").write_bytes(f"pdf source {i}".encode())

    def generate(self, output, **kwargs):
        # PDF page counting is optional; the tests use only the standard library.
        with patch.dict("sys.modules", {"fitz": None}):
            return prepare(self.pdfs, self.schema, output, **kwargs)

    def test_gold_is_empty_and_dimension_is_data_driven(self):
        path = self.generate(self.root / "prepared")
        self.assertEqual(len(read_json(path)["documents"]), 4)
        gold = read_csv(path.parent / "gold.csv")
        self.assertEqual(len(gold), 8)
        self.assertTrue(all(not row["gold_value"] and not row["gold_status"] for row in gold))
        self.assertEqual(read_json(path)["schema_sha256"], digest(read_json(self.schema)))

    def test_duplicate_pdf_content_rejected(self):
        (self.pdfs / "duplicate.pdf").write_bytes((self.pdfs / "document0.PDF").read_bytes())
        with self.assertRaisesRegex(ValueError, "Duplicate PDF"):
            self.generate(self.root / "bad")
        self.assertFalse((self.root / "bad").exists())

    def test_random_subset_reproducible(self):
        first = read_json(self.generate(self.root / "one", sample_documents=2, seed=12))
        second = read_json(self.generate(self.root / "two", sample_documents=2, seed=12))
        self.assertEqual(first, second)
        self.assertEqual(len(first["documents"]), 2)

    def test_preparation_never_overwrites_annotations(self):
        self.generate(self.root / "prepared")
        with self.assertRaisesRegex(ValueError, "already exists"):
            self.generate(self.root / "prepared")

    def test_subset_reference_copies_matching_rows_without_inventing_values(self):
        full = self.generate(self.root / "full")
        subset = self.generate(self.root / "subset", sample_documents=2, seed=12)
        target = self.root / "subset" / "reference.csv"
        copy_gold(subset, full.parent / "gold.csv", target)
        selected = read_csv(target)
        expected_docs = {doc["document_id"] for doc in read_json(subset)["documents"]}
        self.assertEqual(len(selected), 4)
        self.assertEqual({row["document_id"] for row in selected}, expected_docs)
        self.assertTrue(all(not row["gold_value"] for row in selected))

