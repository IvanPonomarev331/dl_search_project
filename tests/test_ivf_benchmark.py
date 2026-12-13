"""Small end-to-end IVF grid with two known clusters and no model downloads."""

import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from src.evaluation.ivf_benchmark import run_ivf_benchmark
from src.retrieval.pipeline import search


class Encoder:
    config = {"revision": "test"}
    device = "cpu"

    def encode(self, texts, *, is_query):
        return torch.tensor([[1., 0.] if text.startswith("left") else [0., 1.]
                             for text in texts])


class Reranker:
    config = {"depth": 12}
    device = "cpu"

    def __init__(self):
        self.documents = {str(i): str(i) for i in range(12)}
        self.seen = []

    def score_pairs(self, text, ids):
        self.seen.extend(ids)
        return [(doc, float(doc)) for doc in ids]


class IVFPipelineTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        configs = self.root / "configs"
        configs.mkdir()
        (configs / "corpus.json").write_text('{"seed":20260605}')
        (configs / "ivf.json").write_text(
            '{"nlist":2,"nprobe":1,"max_iter":10,"grid":{"nlist":[2],"nprobe":[1,2]}}'
        )
        (configs / "rrf.json").write_text('{"k":60,"depth":12}')
        (configs / "bm25.json").write_text('{"tokenizer":"unix_regex_v1","k1":1.5,"b":0.75}')
        corpus = self.root / "data/processed/cqadupstack-unix"
        benchmark = corpus / "benchmark"
        benchmark.mkdir(parents=True)
        docs = [{"_id": str(i), "title": "left" if i < 6 else "right", "text": "x", "url": ""}
                for i in range(12)]
        (corpus / "corpus.jsonl").write_text("".join(json.dumps(doc) + "\n" for doc in docs))
        (benchmark / "queries.jsonl").write_text('{"_id":"51","text":"left"}\n')
        (benchmark / "qrels.tsv").write_text("query-id\tcorpus-id\tscore\n51\t11\t1\n")
        self.reranker = Reranker()
        self.enterContext(patch("src.evaluation.ivf_benchmark.prepare_corpus"))
        self.enterContext(patch("src.retrieval.pipeline.E5Encoder", return_value=Encoder()))
        self.enterContext(patch("src.retrieval.pipeline.CrossEncoder", return_value=self.reranker))

    def test_grid_measures_recall_work_and_final_quality(self):
        result = run_ivf_benchmark(self.root)
        self.assertEqual(result["variants"], 3)
        output = self.root / "artifacts/ivf"
        summary = json.loads((output / "benchmark.json").read_text())
        exact, partial, full = summary["measurements"]
        self.assertEqual(full["recall@100"], 1.)
        self.assertEqual(partial["recall@10"], .6)
        self.assertEqual(partial["recall@100"], .5)
        self.assertEqual(partial["mean_scanned"], 6)
        self.assertEqual(partial["mean_comparisons"], 8)
        self.assertEqual(exact["index_bytes"] + partial["extra_bytes"], partial["index_bytes"])
        self.assertEqual(exact["rerank_ndcg@10"], 1.)
        self.assertEqual(partial["rerank_ndcg@10"], 0.)
        self.assertEqual(full["rerank_ndcg@10"], 1.)
        self.assertCountEqual(self.reranker.seen, self.reranker.documents)
        with (output / "benchmark.csv").open() as source:
            self.assertEqual(len(list(csv.DictReader(source))), 3)
        self.assertFalse((self.root / "artifacts/annotations").exists())

        hits = search(self.root, "left", method="dense", ivf=True, top_k=12)
        self.assertEqual(hits["ivf"], {"nlist": 2, "nprobe": 1})
        self.assertEqual(len(hits["results"]), 6)
        for method in ("dense", "rrf"):
            expected = search(self.root, "left", method=method)
            probed = search(self.root, "left", method=method, ivf=True, nprobe=2)
            self.assertEqual(probed["results"], expected["results"])

    def test_no_silent_fallback_to_exact(self):
        with self.assertRaisesRegex(ValueError, "require --ivf"):
            search(self.root, "q", method="dense", nprobe=2)
        with self.assertRaisesRegex(ValueError, "IVF requires"):
            search(self.root, "q", method="bm25", ivf=True)
