"""
Tests for retrieval evaluation controls and metrics using synthetic data.
"""

import csv
import hashlib
import json
import os
import shutil
import tempfile
import unittest
from pathlib import Path

from evaluation.retrieval import MODES, VARIANTS, freeze_queries, run_retrieval, score_retrieval, normalize_literal


def canonical(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                    separators=(",", ":")).encode()).hexdigest()


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


class RetrievalEvaluationTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.schema = {"fields": [{"field_name": "attribute"}, {"field_name": "second"}]}
        self.manifest = {"version": 1, "schema": self.schema, "schema_sha256": canonical(self.schema), "documents": []}
        self.run = self.root / "reference"
        write(self.run / "schema_used.json", self.schema)
        for doc_id in ("paper-a", "paper-b"):
            source_hash = hashlib.sha256(doc_id.encode()).hexdigest()
            paper_dir = self.root / "papers" / doc_id
            write(paper_dir / "manifest.json", {"document": {"source_sha256": source_hash},
                  "pipeline": {"generation": "generation-1"},
                  "rag_pipeline": {"input_fingerprint": "verified", "collection": doc_id}})
            self.manifest["documents"].append({"document_id": doc_id, "source_sha256": source_hash,
                                               "paper_dir": str(paper_dir), "pdf": str(paper_dir.with_suffix(".pdf"))})
            write(self.run / doc_id / "source_document.json", {"source_sha256": source_hash})
            for index, field in enumerate(("attribute", "second"), 1):
                entry = {"field_name": field, "plans": {agent: {"field_name": field, "agent_id": agent,
                         "queries": [f"{field} {agent} original query"]} for agent in ("A", "B")}}
                write(self.run / doc_id / "fields" / f"{index:03d}_{field}" / "query_plans.json", {field: entry})
        self.manifest_path = self.root / "manifest.json"
        write(self.manifest_path, self.manifest)
        self.queries_dir = self.root / "queries"

    def freeze(self):
        return freeze_queries(self.manifest_path, self.run, self.queries_dir)

    def replay(self, results=None, top_k=3, modes=MODES, variants=()):
        if not self.queries_dir.exists():
            self.freeze()
        calls = []
        class FakeRetriever:
            def __init__(inner, **kwargs):
                inner.mode = kwargs["retrieval_config"]["mode"]
                inner.doc_id = kwargs["paper_output_dir"].name
                calls.append(("init", kwargs))
            def retrieve_multi(inner, queries, **kwargs):
                calls.append(("retrieve", inner.doc_id, inner.mode, queries, kwargs))
                if results is None:
                    return []
                return results(inner.doc_id, queries, inner.mode)
        output = self.root / "retrieval"
        run_retrieval(self.manifest_path, self.queries_dir, output, top_k=top_k,
                      modes=modes, variants=variants, retriever_factory=FakeRetriever)
        return output, calls

    def evidence(self, rows):
        path = self.root / "evidence.csv"
        columns = ["document_id", "field_name", "evidence_id", "group_id", "quote", "page", "source_file", "notes"]
        with path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=columns)
            writer.writeheader()
            for row in rows:
                writer.writerow({column: row.get(column, "") for column in columns})
        return path

    def score(self, rows, results=None):
        output, calls = self.replay(results)
        scored = self.root / "scores"
        score_retrieval(self.manifest_path, self.evidence(rows), output, scored, ks=(1, 3))
        return json.loads((scored / "summary.json").read_text()), scored, calls

    @staticmethod
    def annotation(**overrides):
        return {"document_id": "paper-a", "field_name": "attribute", "evidence_id": "fact-1",
                "group_id": "group-1", "quote": "first fact", "page": "2", "source_file": "text.txt", **overrides}

    def test_freezes_complete_original_plans_by_content_identity(self):
        self.freeze()
        index = json.loads((self.queries_dir / "queries_manifest.json").read_text())
        self.assertEqual(index["manifest_sha256"], canonical(self.manifest))
        self.assertEqual(len(index["documents"]), 2)
        value = json.loads((self.queries_dir / index["documents"][0]["query_plans"]).read_text())
        self.assertEqual(value["attribute"]["plans"]["A"]["queries"], ["attribute A original query"])

    def test_missing_agent_plan_is_not_invented(self):
        path = self.run / "paper-b" / "fields" / "002_second" / "query_plans.json"
        value = json.loads(path.read_text())
        del value["second"]["plans"]["B"]
        write(path, value)
        with self.assertRaisesRegex(ValueError, "finish a dual reference run"):
            self.freeze()
        self.assertFalse(self.queries_dir.exists())

    def test_reference_schema_and_source_mismatch_rejected(self):
        write(self.run / "schema_used.json", {"fields": [{"field_name": "another"}]})
        with self.assertRaisesRegex(ValueError, "schema differs"):
            self.freeze()
        write(self.run / "schema_used.json", self.schema)
        write(self.run / "paper-b" / "source_document.json", {"source_sha256": "not-this-pdf"})
        with self.assertRaisesRegex(ValueError, "found 0"):
            self.freeze()

    def test_frozen_plan_changes_rejected(self):
        self.freeze()
        index = json.loads((self.queries_dir / "queries_manifest.json").read_text())
        path = self.queries_dir / index["documents"][0]["query_plans"]
        value = json.loads(path.read_text())
        value["attribute"]["plans"]["A"]["queries"].append("new query")
        write(path, value)
        with self.assertRaisesRegex(ValueError, "changed after freezing"):
            self.replay()

    def test_replay_controls_queries_filters_modes_and_cache(self):
        output, calls = self.replay()
        retrievals = [call for call in calls if call[0] == "retrieve"]
        self.assertEqual(len(retrievals), 2 * 2 * 2 * 3)
        for call in retrievals:
            self.assertIsNone(call[4]["content_type"])
            self.assertIsNone(call[4]["section_filter"])
            self.assertEqual(call[4]["top_k"], 3)
        for call in calls:
            if call[0] == "init":
                self.assertEqual(call[1]["cache_config"], {"enabled": False})
        metadata = json.loads((output / "metadata.json").read_text())
        self.assertEqual(metadata["status"], "completed")
        self.assertEqual(metadata["agents"], ["A", "B"])

    def test_query_paths_survive_container_to_host_project_relocation(self):
        # The same relative manifest and mounted project layout are used under /app in Docker and under a different absolute path on the host.
        from rag_pipeline import config  # Namespace import before changing cwd.
        original_cwd = Path.cwd()
        for doc in self.manifest["documents"]:
            doc["paper_dir"] = str(Path(doc["paper_dir"]).relative_to(self.root))
            doc["pdf"] = str(Path(doc["pdf"]).relative_to(self.root))
        write(self.manifest_path, self.manifest)
        try:
            os.chdir(self.root)
            results, _ = self.replay()
            metadata = json.loads((results / "metadata.json").read_text())
            self.assertEqual(metadata["queries_dir"], "queries")
            self.assertFalse(Path(metadata["queries_dir"]).is_absolute())
            self.evidence([self.annotation()])
            host_project = self.root.parent / (self.root.name + "_host")
            shutil.copytree(self.root, host_project)
            self.addCleanup(shutil.rmtree, host_project)
            os.chdir(host_project)
            scored = score_retrieval(Path("manifest.json"), Path("evidence.csv"), Path("retrieval"),
                                     Path("scores"), ks=(1, 3))
            self.assertTrue((scored / "summary.json").is_file())
        finally:
            os.chdir(original_cwd)

    def test_hybrid_ablations_change_only_declared_options_and_keep_queries(self):
        output, calls = self.replay(modes=("hybrid",), variants=tuple(VARIANTS))
        metadata = json.loads((output / "metadata.json").read_text())
        self.assertEqual(metadata["modes"], ["hybrid", *VARIANTS])
        baseline = metadata["label_configs"]["hybrid"]
        for label, overrides in VARIANTS.items():
            self.assertEqual(metadata["label_configs"][label], {**baseline, **overrides})
            self.assertEqual(metadata["label_configs"][label]["mode"], "hybrid")
        retrievals = [call for call in calls if call[0] == "retrieve"]
        self.assertEqual(len(retrievals), 2 * 2 * 2 * 3)
        self.assertTrue(all(call[2] == "hybrid" for call in retrievals))
        for doc in ("paper-a", "paper-b"):
            query_sets = [tuple(call[3]) for call in retrievals if call[1] == doc]
            for field in ("attribute", "second"):
                for agent in ("A", "B"):
                    self.assertEqual(query_sets.count((f"{field} {agent} original query",)), 3)
        actual_configs = [call[1]["retrieval_config"] for call in calls if call[0] == "init"]
        self.assertEqual(actual_configs, list(metadata["label_configs"].values()) * 2)

    def test_ablations_require_hybrid_and_reject_unregistered_changes(self):
        for modes, variants, message in ((("dense_only",), tuple(VARIANTS), "require the hybrid baseline"),
                                         (("hybrid",), ("hybrid_arbitrary_weights",), "unique members"),
                                         (("hybrid",), ("hybrid_no_neighbours",) * 2, "unique members")):
            with self.assertRaisesRegex(ValueError, message):
                self.replay(modes=modes, variants=variants)
        self.assertFalse((self.root / "retrieval").exists())

    def test_scores_ablations_with_paired_differences_and_located_context(self):
        self.freeze()
        class ContextRetriever:
            def __init__(inner, **kwargs):
                inner.config = kwargs["retrieval_config"]
            def retrieve_multi(inner, queries, **kwargs):
                if not queries[0].startswith("attribute"):
                    return []
                item = {"text": "seed without the fact", "metadata": {"page": 2, "source_file": "text.txt"}}
                if inner.config["neighbour_chunks"] > 0:
                    item["evidence_window"] = [{"text": "first fact", "location": {"page": 2, "source_file": "text.txt"}}]
                return [item]
        output = self.root / "retrieval"
        run_retrieval(self.manifest_path, self.queries_dir, output, top_k=3, modes=("hybrid",),
                      variants=tuple(VARIANTS), retriever_factory=ContextRetriever)
        scored = self.root / "scores"
        score_retrieval(self.manifest_path, self.evidence([self.annotation()]), output, scored, ks=(1, 3))
        summary = json.loads((scored / "summary.json").read_text())
        self.assertEqual(summary["by_mode"]["hybrid"]["hit_at_1"], 1)
        self.assertEqual(summary["by_mode"]["hybrid_no_neighbours"]["hit_at_1"], 0)
        neighbour = summary["variant_comparisons"]["hybrid_no_neighbours"]
        self.assertEqual(neighbour["pairs"], 2)
        self.assertEqual(neighbour["difference_from_hybrid"]["complete_coverage_at_3"], -1)
        self.assertEqual(summary["variant_comparisons"]["hybrid_no_lexical_reserve"]["difference_from_hybrid"]["hit_at_1"], 0)
        self.assertIn("not end-to-end extraction correctness", (scored / "report.md").read_text())

    def test_modified_variant_controls_cannot_be_scored_as_controlled_ablation(self):
        output, _ = self.replay(modes=("hybrid",), variants=tuple(VARIANTS))
        path = output / "metadata.json"
        metadata = json.loads(path.read_text())
        metadata["label_configs"]["hybrid_no_neighbours"]["rrf_k"] = 999
        write(path, metadata)
        with self.assertRaisesRegex(ValueError, "controlled protocol"):
            score_retrieval(self.manifest_path, self.evidence([self.annotation()]), output, self.root / "scores", ks=(1,))

    def test_alternatives_required_groups_and_located_neighbours(self):
        rows = [self.annotation(), self.annotation(evidence_id="alternative", quote="alternative fact"),
                self.annotation(evidence_id="second fact", group_id="group-2", quote="second fact", page="3")]
        def results(doc, queries, mode):
            if doc != "paper-a" or not queries[0].startswith("attribute"):
                return []
            return [{"id": "first", "text": "irrelevant", "metadata": {"page": 1},
                     "evidence_window": [{"text": "alternative fact", "location": {"page": 2, "source_file": "/app/text.txt"}}]},
                    {"id": "other", "text": "second fact", "metadata": {"page": 99, "source_file": "text.txt"}},
                    {"id": "third", "text": "second fact", "metadata": {"page": 3, "source_file": "text.txt"}}]
        summary, output, _ = self.score(rows, results)
        for values in summary["by_mode"].values():
            self.assertEqual(values["hit_at_1"], 1)
            self.assertEqual(values["group_coverage_at_1"], .5)
            self.assertEqual(values["complete_coverage_at_1"], 0)
            self.assertEqual(values["group_coverage_at_3"], 1)
            self.assertEqual(values["complete_coverage_at_3"], 1)
            self.assertEqual(values["reciprocal_rank"], 1)
        self.assertEqual(summary["annotated_document_fields"], 1)
        self.assertEqual(summary["unannotated_document_fields"], 3)
        self.assertTrue((output / "report.md").is_file())

    def test_wrong_location_or_unlocated_window_does_not_match(self):
        def results(doc, queries, mode):
            return [{"text": "first fact", "metadata": {"page": 5, "source_file": "text.txt"},
                     "evidence_window": [{"text": "first fact"}]},
                    {"text": "first fact", "metadata": {"page": 2, "source_file": "wrong.txt"}}]
        summary, _, _ = self.score([self.annotation()], results)
        self.assertEqual(summary["by_mode"]["hybrid"]["hit_at_3"], 0)

    def test_missing_rankings_are_zero_and_documents_are_not_mixed(self):
        rows = [self.annotation(), self.annotation(document_id="paper-b")]
        def results(doc, queries, mode):
            if doc == "paper-a" and queries[0] == "attribute A original query":
                return [{"text": "first fact", "metadata": {"page": 2, "source_file": "text.txt"}}]
            return []
        summary, _, _ = self.score(rows, results)
        for values in summary["by_mode"].values():
            self.assertEqual(values["evaluated_units"], 4)
            self.assertEqual(values["missing_rankings"], 3)
            self.assertEqual(values["hit_at_3"], .25)

    def test_empty_annotations_not_scored_as_success(self):
        output, _ = self.replay()
        evidence = self.evidence([self.annotation(quote="")])
        with self.assertRaisesRegex(ValueError, "No annotated evidence"):
            score_retrieval(self.manifest_path, evidence, output, self.root / "scores", ks=(1,))

    def test_duplicate_annotation_and_invalid_page_rejected(self):
        output, _ = self.replay()
        for rows, message in (([self.annotation(), self.annotation()], "Duplicate evidence_id"),
                              ([self.annotation(page="0")], "positive 1-based"),
                              ([self.annotation(), self.annotation(evidence_id="new", group_id="different")], "contradictory")):
            with self.assertRaisesRegex(ValueError, message):
                score_retrieval(self.manifest_path, self.evidence(rows), output, self.root / "scores", ks=(1,))

    def test_index_change_prevents_scoring_mixed_generations(self):
        output, _ = self.replay()
        path = Path(self.manifest["documents"][0]["paper_dir"]) / "manifest.json"
        value = json.loads(path.read_text())
        value["pipeline"]["generation"] = "new generation"
        write(path, value)
        with self.assertRaisesRegex(ValueError, "Index changed since replay"):
            score_retrieval(self.manifest_path, self.evidence([self.annotation()]), output, self.root / "scores", ks=(1,))

    def test_unicode_whitespace_dash_normalization_without_ocr_guess(self):
        self.assertEqual(normalize_literal("Value:  10 – 20\n units"), normalize_literal("value: 10-20 units"))
        self.assertNotEqual(normalize_literal("10e20"), normalize_literal("10–20"))


if __name__ == "__main__":
    unittest.main()
