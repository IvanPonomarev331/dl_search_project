"""Verify the extra reranker judgments without touching the actual annotation pool."""

import json
import tempfile
import unittest
from pathlib import Path

from src.evaluation.annotations import export_candidates


def ranking(start):
    return [(str(start + i), float(10 - i)) for i in range(10)]


class RerankAnnotationTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.base = self.root / "artifacts/annotations"
        self.extra = self.root / "artifacts/rerank"
        self.corpus = self.root / "corpus.jsonl"
        with self.corpus.open("w", encoding="utf-8") as out:
            for i in range(1, 16):
                row = {"_id": str(i), "title": f"Doc {i}", "text": "</script> qrels.tsv", "url": ""}
                out.write(json.dumps(row) + "\n")
        self.queries = [{"_id": "a", "split": "dev", "text": "first"},
                        {"_id": "b", "split": "test", "text": "second"}]
        self.runs = [{"bm25": ranking(1), "dense": ranking(2), "rrf": ranking(3)},
                     {"bm25": ranking(1), "dense": ranking(2), "rrf": ranking(4)}]

    def export(self):
        return export_candidates(self.root, self.corpus, self.queries, self.runs, pool_seed=20260605)

    def test_only_new_pairs_and_identical_original_files(self):
        original = self.export()
        files = {path: path.read_bytes() for path in self.base.iterdir()}
        self.runs = [{"rerank": ranking(5), **run} for run in self.runs]
        result = self.export()
        delta = result.pop("rerank")
        self.assertEqual(result, original)
        self.assertEqual(files, {path: path.read_bytes() for path in self.base.iterdir()})
        self.assertEqual(json.loads((self.extra / "summary.json").read_text()), delta)
        self.assertEqual(delta["pairs_by_split"], {"dev": 2, "test": 1})
        self.assertEqual(delta["unique_pairs"], 3)
        hits = (self.extra / "annotation_candidates.jsonl").read_text().splitlines()
        self.assertEqual([json.loads(s)["rank"] for s in hits], list(range(1, 11)) * 2)
        pool = [json.loads(s) for s in (self.extra / "pool.jsonl").read_text().splitlines()]
        self.assertEqual({(r["query_id"], r["document_id"]) for r in pool},
                         {("a", "13"), ("a", "14"), ("b", "14")})
        self.assertTrue(all(r["relevance"] is None and not {"score", "rank"} & r.keys()
                            for r in pool))
        page = (self.extra / "annotate.html").read_text()
        self.assertIn('a.download = "qrels_rerank.tsv"', page)
        self.assertIn(delta["pool_sha256"], page)
        payload = page.split('id="pool">', 1)[1].split("</script>", 1)[0]
        self.assertEqual(json.loads(payload)[0]["text"], "</script> qrels.tsv")

    def test_no_new_pairs(self):
        self.runs = [dict(run, rerank=ranking(1)) for run in self.runs]
        self.assertEqual(self.export()["rerank"]["unique_pairs"], 0)
        self.assertEqual((self.extra / "pool.jsonl").read_text(), "")
        self.assertNotIn("<script", (self.extra / "annotate.html").read_text())

    def test_rejects_changed_base_before_overwriting_artifacts(self):
        self.export()
        files = {p: p.read_bytes() for p in (self.root / "artifacts").rglob("*") if p.is_file()}
        self.runs = [dict(run, rrf=ranking(6), rerank=ranking(5)) for run in self.runs]
        with self.assertRaisesRegex(ValueError, "Existing annotation pool differs"):
            self.export()
        self.assertFalse(self.extra.exists())
        for path, content in files.items():
            self.assertEqual(path.read_bytes(), content)


if __name__ == "__main__":
    unittest.main()
