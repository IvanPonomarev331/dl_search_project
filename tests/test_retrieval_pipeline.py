import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import main as cli
from src.data.prepare import file_sha256
from src.retrieval.pipeline import (
    build_index, evaluate_benchmark, export_annotation_candidates, search,
)
from src.retrieval.tokenizer import TOKENIZER_VERSION


class RetrievalPipelineTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        config = self.root / "configs/bm25.json"
        config.parent.mkdir()
        config.write_text(json.dumps({"k1": 1.5, "b": 0.75,
                                      "tokenizer": TOKENIZER_VERSION}), encoding="utf-8")
        self.corpus = self.root / "data/processed/cqadupstack-unix/corpus.jsonl"
        self.corpus.parent.mkdir(parents=True)
        rows = [
            {"_id": "1", "title": "Copy hidden files", "text": "Copy hidden files too.",
             "url": "https://unix.stackexchange.com/questions/1"},
            {"_id": "2", "title": "Network routes", "text": "Inspect a route table.",
             "url": "https://unix.stackexchange.com/questions/2"},
        ]
        self.corpus.write_text("".join(json.dumps(row) + "\n" for row in rows),
                               encoding="utf-8")
        benchmark = self.corpus.parent / "benchmark"
        benchmark.mkdir()
        (benchmark / "queries.jsonl").write_text(
            json.dumps({"_id": "101", "text": "copy hidden"}) + "\n", encoding="utf-8"
        )
        (benchmark / "qrels.tsv").write_text(
            "query-id\tcorpus-id\tscore\n101\t1\t1\n", encoding="utf-8"
        )
        own = self.root / "data/annotations/queries.jsonl"
        own.parent.mkdir()
        own.write_text(json.dumps({"_id": "own-1", "split": "dev",
                                   "text": "copy hidden"}) + "\n", encoding="utf-8")

    def test_build_search_metrics_and_candidates(self):
        index = build_index(self.root)
        result = search(self.root, "COPY hidden")
        self.assertEqual(result["results"][0]["document_id"], "1")
        self.assertEqual(result["results"][0]["title"], "Copy hidden files")
        summary = evaluate_benchmark(self.root, index)
        self.assertEqual(summary["queries"], 1)
        self.assertEqual(summary["metrics"], {"nDCG@10": 1.0, "MAP": 1.0, "MRR": 1.0})
        self.assertEqual(export_annotation_candidates(self.root, index), 1)
        candidate = json.loads(
            (self.root / "artifacts/bm25/annotation_candidates.jsonl").read_text()
        )
        self.assertIsNone(candidate["relevance"])
        self.assertEqual(candidate["text"], "Copy hidden files too.")
        self.assertEqual(candidate["split"], "dev")

    def test_cli_build_and_search_with_both_limit_flags(self):
        def run(*args):
            with (
                patch.object(cli, "PROJECT_ROOT", self.root),
                patch("sys.argv", ["main.py", *args]),
                patch("sys.stdout", new_callable=io.StringIO) as out,
            ):
                self.assertEqual(cli.main(), 0)
                return json.loads(out.getvalue())

        self.assertEqual(run("build-index")["documents"], 2)
        default = run("search", "copy network")
        self.assertEqual(len(default["results"]), 2)
        for flag in ("--top-k", "--limit"):
            result = run("search", "copy network", flag, "1")
            self.assertEqual(result["results"], default["results"][:1])

    def test_index_is_repeatable_and_changed_corpus_requires_rebuilding(self):
        build_index(self.root)
        path = self.root / "artifacts/index/bm25.json"
        first = file_sha256(path)
        build_index(self.root)
        self.assertEqual(file_sha256(path), first)
        self.corpus.write_text(self.corpus.read_text().replace("too.", "newword too."),
                               encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "changed"):
            search(self.root, "newword")
        build_index(self.root)
        self.assertEqual(search(self.root, "newword")["results"][0]["document_id"], "1")

    def test_changed_search_text_implementation_invalidates_index(self):
        build_index(self.root)
        original_hash = file_sha256

        def changed_dataset(path):
            if path.name == "dataset.py":
                return "changed-dataset-code"
            return original_hash(path)

        with patch("src.retrieval.pipeline.file_sha256", side_effect=changed_dataset):
            with self.assertRaisesRegex(ValueError, "changed"):
                search(self.root, "hidden")


if __name__ == "__main__":
    unittest.main()
