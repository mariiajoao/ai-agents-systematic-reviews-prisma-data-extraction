"""
Tests for human reference values, explicit mappings and missing-data handling.
"""

import tempfile
import unittest
from pathlib import Path

from evaluation.common import digest, read_csv, read_json, write_csv, write_json
from evaluation.reference import draft_mapping, import_gold


class ReferenceTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.schema = {"fields": [{"field_name": "measurement"}, {"field_name": "study_design"}]}
        self.schema_path = self.root / "schema.json"
        write_json(self.schema_path, self.schema)
        self.manifest = self.root / "manifest.json"
        write_json(self.manifest, {"version": 1, "schema": self.schema, "schema_sha256": digest(self.schema),
                                  "documents": [{"document_id": "paper_1", "source_sha256": "unique"}]})
        self.source = self.root / "source.csv"
        self.headers = ["Paper", "Measurement", "Study design"]
        write_csv(self.source, self.headers, [{"Paper": "paper 1", "Measurement": " 12–18, units ", "Study design": ""}])
        self.mapping = self.root / "mapping.json"
        draft_mapping(self.schema_path, self.source, self.mapping, id_column="Paper", id_normalisation="spaces_to_underscores")
        self.output = self.root / "gold.csv"

    def test_values_preserved_blank_stays_unassessed_and_source_unchanged(self):
        original = self.source.read_bytes()
        import_gold(self.manifest, self.source, self.mapping, self.output)
        rows = read_csv(self.output)
        self.assertEqual(rows[0]["gold_value"], " 12–18, units ")
        self.assertEqual(rows[1]["gold_status"], "")
        self.assertEqual(self.source.read_bytes(), original)
        report = read_json(self.output.with_suffix(".import.json"))
        self.assertTrue(report["scientific_verification_required"])
        self.assertEqual(report["pending_pairs"], 1)

    def test_ambiguous_header_match_needs_explicit_mapping(self):
        write_csv(self.source, ["Paper", "Measurement", "Measure ment", "Design"], [])
        draft_mapping(self.schema_path, self.source, self.root / "draft.json", id_column="Paper")
        mapping = read_json(self.root / "draft.json")
        self.assertIsNone(mapping["columns"]["measurement"])
        self.assertIsNone(mapping["columns"]["study_design"])

    def test_unmapped_or_shared_columns_rejected(self):
        mapping = read_json(self.mapping)
        mapping["columns"]["study_design"] = None
        write_json(self.mapping, mapping)
        with self.assertRaisesRegex(ValueError, "Map every"):
            import_gold(self.manifest, self.source, self.mapping, self.output)
        mapping["columns"]["study_design"] = "Measurement"
        write_json(self.mapping, mapping)
        with self.assertRaisesRegex(ValueError, "one field"):
            import_gold(self.manifest, self.source, self.mapping, self.output)
        self.assertFalse(self.output.exists())

    def test_schema_change_rejected(self):
        mapping = read_json(self.mapping)
        mapping["schema_sha256"] = "changed"
        write_json(self.mapping, mapping)
        with self.assertRaisesRegex(ValueError, "schema identity"):
            import_gold(self.manifest, self.source, self.mapping, self.output)

    def test_duplicate_or_missing_ids_rejected(self):
        write_csv(self.source, self.headers, [{"Paper": "paper 1"}, {"Paper": "paper_1"}])
        with self.assertRaisesRegex(ValueError, "duplicate"):
            import_gold(self.manifest, self.source, self.mapping, self.output)
        write_csv(self.source, self.headers, [{"Paper": "other"}])
        with self.assertRaisesRegex(ValueError, "lacks selected"):
            import_gold(self.manifest, self.source, self.mapping, self.output)

    def test_import_and_mapping_never_overwrite_human_work(self):
        import_gold(self.manifest, self.source, self.mapping, self.output)
        with self.assertRaisesRegex(ValueError, "already exists"):
            import_gold(self.manifest, self.source, self.mapping, self.output)
        with self.assertRaisesRegex(ValueError, "already exists"):
            draft_mapping(self.schema_path, self.source, self.mapping, id_column="Paper")


if __name__ == "__main__":
    unittest.main()
