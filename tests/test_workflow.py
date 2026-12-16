import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from src.data.prepare import file_sha256
from src.evaluation.workflow import evaluate_manual, reproduce
from src.retrieval.rerank import CrossEncoder


HEADER = "query-id\tcorpus-id\tscore\n"


class Encoder:
    config = {"revision": "fixture"}
    device = "cpu"

    def encode(self, texts, *, is_query):
        if is_query:
            return torch.tensor([[1., 0.]] * len(texts))
        vectors = [[float(text.split()[1]), 1.] for text in texts]
        return torch.nn.functional.normalize(torch.tensor(vectors), dim=1)


class Reranker(CrossEncoder):
    def __init__(self):
        self.config = {"depth": 12}
        self.device = "cpu"
        self.documents = {f"{i:02}": str(i) for i in range(1, 13)}
        self.pairs = []

    def score_pairs(self, query, ids):
        self.pairs.extend((query, doc) for doc in ids)
        return [(doc, float(doc)) for doc in ids]


class WorkflowTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        cfg = self.root / "configs"
        cfg.mkdir()
        (cfg / "rrf.json").write_text('{"k":60,"depth":12}')
        (cfg / "ivf.json").write_text(
            '{"nlist":2,"nprobe":1,"max_iter":10,"grid":{"nlist":[2],"nprobe":[1,2]}}'
        )
        (cfg / "bm25.json").write_text('{"tokenizer":"unix_regex_v1","k1":1.5,"b":0.75}')
        mirror = self.root / "mirror"
        mirror.mkdir()
        docs = [{"_id": f"{i:02}", "title": f"same {i}", "text": "body"} for i in range(1, 13)]
        (mirror / "corpus.jsonl").write_text("".join(json.dumps(doc) + "\n" for doc in docs))
        (mirror / "queries.jsonl").write_text('{"_id":"99","text":"same benchmark"}\n')
        (mirror / "qrels.tsv").write_text(HEADER + "99\t12\t1\n")
        cfg_data = {
            "dataset": "cqadupstack-unix", "seed": 20260605,
            "source": {"files": {p.name: {"url": p.as_uri(), "sha256": file_sha256(p)}
                                 for p in mirror.iterdir()}},
            "expected_counts": {"documents": 12, "queries": 1, "qrels": 1},
        }
        (cfg / "corpus.json").write_text(json.dumps(cfg_data))
        self.own = self.root / "data/annotations"
        self.own.mkdir(parents=True)
        (self.own / "queries.jsonl").write_text(
            '{"_id":"d","split":"dev","text":"same dev"}\n'
            '{"_id":"t","split":"test","text":"same test"}\n'
        )
        self.artifacts = self.root / "artifacts"
        self.base = self.artifacts / "evaluation/golden"
        self.ce = Reranker()
        self.enterContext(patch("src.retrieval.pipeline.E5Encoder", return_value=Encoder()))
        self.enterContext(patch("src.retrieval.pipeline.CrossEncoder", return_value=self.ce))

    def test_from_scratch_partial_then_full_grades(self):
        result = reproduce(self.root)
        self.assertEqual(result["manual"]["coverage"]["missing"], 24)
        self.assertEqual(result["manual"]["evaluated_splits"], [])
        self.assertEqual(len(self.ce.pairs), 36)
        self.assertTrue((self.artifacts / "ivf/tradeoffs.svg").is_file())
        self.assertTrue((self.artifacts / "evaluation/benchmark/errors.md").is_file())
        self.assertTrue((self.artifacts / "evaluation/reproduction.json").is_file())
        self.assertEqual(result["benchmark"]["rerank"]["nDCG@10"], 1.)
        self.assertFalse((self.base / "test/results.csv").exists())

        dev = "".join(f"d\t{i:02}\t0\n" for i in range(1, 13))
        test = "".join(f"t\t{i:02}\t{int(i == 11)}\n" for i in range(1, 12))
        (self.own / "qrels.tsv").write_text(HEADER + dev + test)
        partial = evaluate_manual(self.root)
        self.assertEqual(partial["evaluated_splits"], ["dev"])
        self.assertEqual(partial["results"]["dev"]["no_known_positive"], ["d"])
        self.assertFalse((self.base / "dev/significance.json").exists())
        self.assertEqual((self.base / "missing.tsv").read_text().splitlines()[1:], ["t\t12"])
        extra = self.own / "qrels_rerank.tsv"
        extra.write_text(HEADER + "t\t12\t2\n")
        full = evaluate_manual(self.root)
        self.assertTrue(full["coverage"]["complete"])
        report = full["results"]["test"]
        self.assertEqual(report["queries"], 1)
        self.assertEqual(report["metrics"]["rerank"], {"nDCG@10": 1., "MAP": 1., "MRR": 1.})
        self.assertEqual(report["metrics"]["bm25"]["nDCG@10"], 0.)
        self.assertAlmostEqual(report["metrics"]["bm25"]["MAP"], (1 / 11 + 2 / 12) / 2)
        self.assertEqual(report["significance"]["mean_delta"], 1.)
        self.assertEqual(report["significance"]["mode"], "exact")
        self.assertEqual(len(report["ablations"]), 2)
        for row in report["ablations"]:
            scores = report["metrics"]
            expected = scores[row["with"]]["nDCG@10"] - scores[row["without"]]["nDCG@10"]
            self.assertEqual(row["nDCG@10"], expected)
        with (self.base / "test/results.csv").open() as source:
            self.assertEqual(len(list(csv.DictReader(source))), 4)
        self.assertEqual(evaluate_manual(self.root), full)
        self.assertEqual(extra.read_text(), HEADER + "t\t12\t2\n")
        extra.write_text(HEADER)
        evaluate_manual(self.root)
        self.assertFalse((self.base / "test/results.csv").exists())

    def test_restore_missing_page_and_protect_other_inputs(self):
        reproduce(self.root)
        base = self.artifacts / "annotations/annotate.html"
        extra = self.artifacts / "rerank/annotate.html"
        before = base.read_bytes(), extra.read_bytes()
        extra.unlink()
        with patch("src.data.prepare.urlopen", side_effect=AssertionError("unexpected network")):
            reproduce(self.root)
        self.assertEqual((base.read_bytes(), extra.read_bytes()), before)
        (self.own / "qrels.tsv").write_text(HEADER + "99\t12\t1\n")
        with self.assertRaisesRegex(ValueError, "unknown query ID"):
            evaluate_manual(self.root)
        self.assertFalse((self.base / "test/results.csv").exists())
