import tempfile
import unittest
from pathlib import Path

from src.evaluation.errors import write_errors


class ErrorReportTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.output = Path(tmp.name) / "report"
        self.docs = {
            doc: {"title": name, "url": f"https://unix.stackexchange.com/questions/{doc}"}
            for doc, name in {"1": "A | B", "2": "Off topic", "3": "No label"}.items()
        }

    def report(self, scores, labels=None):
        if labels is None:
            labels = {q: {"1": 2} for q in scores}
        runs = {}
        for method, ranks in (("bm25", {"1": 1}), ("dense", {}), ("rrf", {"1": 4}),
                              ("rerank", {"1": 15})):
            runs[method] = [
                {"query_id": q, "query": "why <defunct>?", "positive_ranks": ranks,
                 "nDCG@10": pair[0 if method == "bm25" else 1],
                 "top10": [{"document_id": "2"}, {"document_id": "3"}]}
                for q, pair in scores.items()
            ]
        runs["bm25"].reverse()
        write_errors(self.output, runs, labels, self.docs)
        return (self.output / "errors.md").read_text(encoding="utf-8")

    def test_ties_limit_and_shared_details(self):
        text = self.report({"b": (.5, 0), "a": (.5, 0), "c": (.75, 0), "d": (.25, 0),
                            "e": (.1, 0), "f": (1., .125), "g": (0., .25)})
        first, second = text.split("## Падения относительно BM25")

        def ids(section):
            return [line.split()[1] for line in section.splitlines() if line.startswith("| ")][1:]

        self.assertEqual(ids(first), ["c", "a", "b", "d", "e"])
        self.assertEqual(ids(second.split("## Документы")[0]), ["f", "c", "a", "b", "d"])
        self.assertEqual(text.count("### "), 6)
        self.assertEqual(text.count("### a\n"), 1)

    def test_ranks_and_grades(self):
        text = self.report({"q": (1., 0.)}, {"q": {"1": 2, "2": 0}})
        self.assertIn("why &lt;defunct&gt;?", text)
        self.assertIn(r"[1 · A \| B](https://unix.stackexchange.com/questions/1)", text)
        self.assertIn("| 2 | 1 | — | 4 | 15 | Выпал из топ-10 после MiniLM", text)
        self.assertIn("questions/2) — оценка 0", text)
        self.assertIn("questions/3) — нет оценки", text)

    def test_no_drops_and_queries_without_positives(self):
        text = self.report({"a": (.5, .5), "b": (0., .5), "c": (0., 0.), "d": (0., 0.)},
                           {"a": {"1": 1}, "b": {"1": 1}, "c": {"1": 0}})
        self.assertIn("без положительных оценок — 2.", text)
        self.assertIn("Их ID — c, d.", text)
        self.assertIn("## Падения относительно BM25\n\nНет подходящих запросов.", text)
        self.assertEqual(text.count("### "), 2)
        self.assertNotIn("### ", self.report({"z": (0., 0.)}, {}))
