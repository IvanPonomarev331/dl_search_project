import json
import tempfile
import unittest
from pathlib import Path

from src.evaluation.golden_set import coverage, read_qrels, read_queries


HEADER = "query-id\tcorpus-id\tscore\n"


class GoldenSetTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.queries = [
            {"_id": "q2", "split": "dev", "text": "Bash?", "source": "assistant_proposed"},
            {"_id": "q1", "split": "test", "text": "Linux?"},
        ]
        self.query_ids = {"q1", "q2"}
        self.documents = {"1", "2", "3"}

    def write(self, name, text):
        path = self.root / name
        path.write_text(text, encoding="utf-8")
        return path

    def test_query_order_provenance_and_invalid_rows(self):
        path = self.write("queries.jsonl", "\n".join(map(json.dumps, self.queries)))
        self.assertEqual(read_queries(path), self.queries)
        for bad in ({"_id": ""}, {"_id": 42}, {"_id": "q2"}, {"_id": "q\t1"},
                    {"split": "train"}, {"text": " "}, {"source": None}):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "queries.jsonl:2"):
                rows = [self.queries[0], {**self.queries[1], **bad}]
                read_queries(self.write("queries.jsonl", "\n".join(map(json.dumps, rows))))
        for bad in ("", "[]", "{}", "{"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                read_queries(self.write("queries.jsonl", bad))

    def test_merge_and_binary_benchmark(self):
        base = self.write("qrels.tsv", HEADER + "q1\t1\t0\nq2\t2\t1\n")
        extra = self.write("qrels_rerank.tsv", HEADER + "q1\t2\t2\n")
        labels = read_qrels([base, extra], self.query_ids, self.documents)
        self.assertEqual(labels, {"q1": {"1": 0, "2": 2}, "q2": {"2": 1}})
        binary = self.write("benchmark.tsv", HEADER + "103549\t2677\t1\n")
        self.assertEqual(read_qrels([binary], {"103549"}, {"2677"}), {"103549": {"2677": 1}})
        for paths in ([], [self.write("empty.tsv", HEADER)]):
            self.assertEqual(read_qrels(paths, self.query_ids, self.documents), {})

    def test_duplicate_pair_within_or_across_files(self):
        first = self.write("base.tsv", HEADER + "q1\t1\t0\n")
        second = self.write("extra.tsv", HEADER + "q1\t1\t2\n")
        repeated = self.write("bad.tsv", HEADER + "q1\t1\t0\n" * 2)
        for paths in ([first, second], [repeated]):
            with self.assertRaisesRegex(ValueError, "duplicate judgment"):
                read_qrels(paths, self.query_ids, self.documents)

    def test_invalid_qrels(self):
        for bad in ("", "query-id\tcorpus-id\tgrade\n", "q1\t1\t0\n"):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "header"):
                read_qrels([self.write("q.tsv", bad)], self.query_ids, self.documents)
        for bad in ("q3\t1\t1", "q1\t4\t2", "q1\t1\t-1", "q1\t1\t3", "q1\t1\t1.0",
                    "\t1\t0", "q1\t\t0", "q1\t1\t", "q1\t1", "q1\t1\t0\t2", '"'):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "q.tsv:2"):
                path = self.write("q.tsv", HEADER + bad + "\n")
                read_qrels([path], self.query_ids, self.documents)

    def test_zero_counts_as_judged_but_extras_do_not_cover_gaps(self):
        expected = {("q2", "1"), ("q1", "2"), ("q1", "1")}
        labels = {"q2": {"1": 0}, "q1": {"3": 2}}
        report = coverage(self.queries, labels, expected)
        self.assertEqual(report["missing_pairs"], [("q1", "1"), ("q1", "2")])
        self.assertEqual(report["by_split"]["dev"],
                         {"expected": 1, "judged": 1, "missing": 0, "extra": 0, "complete": True})
        self.assertEqual(report["by_split"]["test"],
                         {"expected": 2, "judged": 0, "missing": 2, "extra": 1, "complete": False})
        self.assertFalse(report["complete"])
        self.assertEqual(report["judged"], 1)
        self.assertEqual(report["extra"], 1)
        self.assertEqual(coverage(self.queries, {}, expected)["missing"], 3)
        labels["q1"].update({"1": 0, "2": 1})
        self.assertTrue(coverage(self.queries, labels, expected)["complete"])
