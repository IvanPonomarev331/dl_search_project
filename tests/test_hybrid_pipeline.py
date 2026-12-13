"""Offline checks for three aligned top tens and the manual annotation file."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from src.data.prepare import file_sha256
from src.retrieval.pipeline import run_retrieval, search


class FakeEncoder:
    config = {"revision": "test"}
    device = "cpu"

    def encode(self, texts, *, is_query):
        if is_query:
            return torch.tensor([[1., 0.]] * len(texts))
        # Lexical scores tie and sort by ID. Dense ranks IDs in reverse.
        rows = [[float(text.split()[1]), 1.] for text in texts]
        return torch.nn.functional.normalize(torch.tensor(rows), dim=1)


def jsonl(path):
    with path.open(encoding="utf-8") as source:
        return [json.loads(line) for line in source]


class HybridPipelineTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.output = self.root / "artifacts"
        configs = self.root / "configs"
        configs.mkdir()
        (configs / "corpus.json").write_text('{"seed":20260605}')
        (configs / "rrf.json").write_text('{"k":60,"depth":12}')
        (configs / "bm25.json").write_text('{"tokenizer":"unix_regex_v1","k1":1.5,"b":0.75}')
        corpus = self.root / "data/processed/cqadupstack-unix"
        benchmark = corpus / "benchmark"
        benchmark.mkdir(parents=True)
        docs = [
            {"_id": f"{i:02}", "title": f"same {i}", "text": "</script> & <tag>", "url": ""}
            for i in range(1, 13)
        ]
        (corpus / "corpus.jsonl").write_text("".join(json.dumps(doc) + "\n" for doc in docs))
        (benchmark / "queries.jsonl").write_text('{"_id":"51","text":"same"}\n')
        (benchmark / "qrels.tsv").write_text("query-id\tcorpus-id\tscore\n51\t12\t1\n")
        self.own = self.root / "data/annotations"
        self.own.mkdir()
        (self.own / "queries.jsonl").write_text(
            '{"_id":"q1","text":"same","split":"dev"}\n'
            '{"_id":"q2","text":"same","split":"test"}\n'
        )
        (self.own / "qrels.tsv").write_text("preserve existing labels")
        self.enterContext(patch("src.retrieval.pipeline.prepare_corpus"))
        self.enterContext(patch("src.retrieval.pipeline.E5Encoder", return_value=FakeEncoder()))

    def test_runs_pool_and_reproducibility(self):
        result = run_retrieval(self.root)
        self.assertEqual(result["annotations"]["pairs_by_split"], {"dev": 12, "test": 12})
        self.assertEqual(result["benchmark"]["dense"]["nDCG@10"], 1.)
        self.assertEqual(result["benchmark"]["bm25"]["nDCG@10"], 0.)
        self.assertEqual(result["benchmark"]["bm25"]["MAP"], 1 / 12)
        for method in ("bm25", "dense", "rrf"):
            rows = jsonl(self.output / method / "annotation_candidates.jsonl")
            self.assertEqual(len(rows), 20)
            self.assertEqual([r["rank"] for r in rows], list(range(1, 11)) * 2)
            result = search(self.root, "same", method=method, top_k=1)["results"][0]
            self.assertEqual(result["document_id"], rows[0]["document_id"])
            if method == "rrf":
                # Both methods contribute even though the UI requests only one result.
                self.assertAlmostEqual(result["score"], 1 / 61 + 1 / 72)

        directory = self.output / "annotations"
        pool = jsonl(directory / "pool.jsonl")
        self.assertEqual(len(pool), 24)
        self.assertEqual(len({(r["query_id"], r["document_id"]) for r in pool}), 24)
        for row in pool:
            self.assertIsNone(row.pop("relevance"))
            self.assertTrue({"score", "rank", "method"}.isdisjoint(row))
        page = directory / "annotate.html"
        content = page.read_text()
        payload = content.split('id="pool">', 1)[1].split("</script>", 1)[0]
        self.assertNotIn("<", payload)
        self.assertEqual(json.loads(payload), pool)
        self.assertIn(file_sha256(directory / "pool.jsonl"), content)
        run_retrieval(self.root, benchmark=False)
        self.assertEqual(content, page.read_text())
        self.assertEqual((self.own / "qrels.tsv").read_text(), "preserve existing labels")

    def test_missing_lexical_hits_do_not_silently_make_an_incomplete_pool(self):
        (self.own / "queries.jsonl").write_text('{"_id":"q","text":"missing","split":"dev"}\n')
        with self.assertRaisesRegex(ValueError, "10 distinct results from bm25"):
            run_retrieval(self.root)
        self.assertFalse((self.output / "annotations/annotate.html").exists())

    def test_rerank_precedes_cutoff_and_does_not_change_rrf(self):
        baseline = run_retrieval(self.root)
        fused = jsonl(self.output / "rrf/annotation_candidates.jsonl")
        # Promote the last of 12 candidates, outside the displayed RRF top ten.
        with patch("src.retrieval.pipeline.CrossEncoder") as cls:
            ce = cls.return_value
            ce.config = {"depth": 12}
            ce.device = "cpu"
            ce.rerank.side_effect = lambda text, hits: [
                (doc_id, float(-i)) for i, (doc_id, _) in enumerate(reversed(hits))
            ]
            result = run_retrieval(self.root, rerank=True)
            first = search(self.root, "same", method="rerank", top_k=1)["results"][0]
            self.assertEqual(len(ce.rerank.call_args.args[1]), 12)
        self.assertEqual(baseline["benchmark"]["rrf"], result["benchmark"]["rrf"])
        self.assertEqual(fused, jsonl(self.output / "rrf/annotation_candidates.jsonl"))
        self.assertNotIn(first["document_id"], {r["document_id"] for r in fused})
        hits = jsonl(self.output / "rerank/annotation_candidates.jsonl")
        self.assertEqual(hits[0]["document_id"], first["document_id"])
        self.assertEqual(result["benchmark"]["rerank"]["nDCG@10"], 0.)
        self.assertEqual(result["benchmark"]["rerank"]["MAP"], 1 / 11)


if __name__ == "__main__":
    unittest.main()
