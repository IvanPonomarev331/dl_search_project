"""Check the homework BM25 formula and persisted inverted-index contract."""

import json
import math
import tempfile
import unittest
from pathlib import Path

from src.retrieval.bm25 import BM25
from src.retrieval.index import InvertedIndex


def document(document_id: str, text: str) -> dict[str, str]:
    return {
        "_id": document_id,
        "title": f"Question {document_id}: ё",
        "url": f"https://unix.stackexchange.com/questions/{document_id}",
        "search_text": text,
    }


class BM25Tests(unittest.TestCase):
    def setUp(self) -> None:
        self.records = [
            document("doc-c", "alpha alpha beta"),
            document("doc-a", "alpha beta beta beta"),
            document("doc-b", "gamma"),
        ]
        self.index = InvertedIndex.build(iter(self.records), str.split)

    def test_default_scores_match_an_analytic_three_document_example(self) -> None:
        # N=3, df(alpha)=df(beta)=2, avgdl=8/3. Substitution of k1=3/2,
        # b=3/4 gives these exact rational TF factors for lengths 3 and 4.
        # Keeping the expected values as fractions avoids duplicating the scorer.
        idf = math.log(8 / 5)
        expected = [
            ("doc-c", idf * (320 / 233 + 160 / 169)),
            ("doc-a", idf * (40 / 49 + 40 / 27)),
        ]
        ranking = BM25(self.index).search(["alpha", "beta"], top_k=None)
        self.assertEqual([item[0] for item in ranking], [item[0] for item in expected])
        for (_, score), (_, expected_score) in zip(ranking, expected, strict=True):
            self.assertAlmostEqual(score, expected_score, places=12)

    def test_repeated_query_terms_double_scores_without_changing_order(self) -> None:
        scorer = BM25(self.index)
        once = scorer.search(["alpha"], top_k=None)
        twice = scorer.search(["alpha", "alpha"], top_k=None)
        self.assertEqual([item[0] for item in once], [item[0] for item in twice])
        for (_, score), (_, doubled) in zip(once, twice, strict=True):
            self.assertAlmostEqual(doubled, 2 * score, places=12)

    def test_ties_use_document_ids_and_top_k_matches_the_full_ranking(self) -> None:
        index = InvertedIndex.build(
            [document("z", "same"), document("a", "same"), document("b", "other")],
            str.split,
        )
        scorer = BM25(index)
        full = scorer.search(["same"], top_k=None)
        self.assertEqual([document_id for document_id, _ in full], ["a", "z"])
        self.assertEqual(scorer.search(["same"], top_k=1), full[:1])
        self.assertEqual(scorer.search(["same"], top_k=50), full)
        self.assertTrue(all(score > 0 for _, score in full))

    def test_empty_and_unknown_queries_return_no_candidates(self) -> None:
        scorer = BM25(self.index)
        self.assertEqual(scorer.search([]), [])
        self.assertEqual(scorer.search(["not-in-the-index"]), [])
        self.assertEqual(
            scorer.search(["alpha", "not-in-the-index"]), scorer.search(["alpha"])
        )

    def test_zero_length_documents_are_kept_when_the_corpus_has_tokens(self) -> None:
        index = InvertedIndex.build(
            [document("empty", ""), document("nonempty", "alpha")], str.split
        )
        self.assertEqual(index.doc_lengths, {"empty": 0, "nonempty": 1})
        self.assertEqual(index.avg_doc_length, 0.5)
        self.assertEqual(
            [document_id for document_id, _ in BM25(index).search(["alpha"])],
            ["nonempty"],
        )

    def test_invalid_scoring_parameters_are_rejected(self) -> None:
        for k1 in (0, -1, math.nan, math.inf, -math.inf):
            with self.subTest(k1=k1), self.assertRaises(ValueError):
                BM25(self.index, k1=k1)
        for b in (-0.1, 1.1, math.nan, math.inf, -math.inf):
            with self.subTest(b=b), self.assertRaises(ValueError):
                BM25(self.index, b=b)
        # Both endpoints of the allowed length-normalization range are usable.
        self.assertTrue(BM25(self.index, b=0).search(["alpha"]))
        self.assertTrue(BM25(self.index, b=1).search(["alpha"]))

    def test_invalid_top_k_is_rejected_even_for_an_empty_query(self) -> None:
        scorer = BM25(self.index)
        for top_k in (0, -1, 1.5, True, "2"):
            with self.subTest(top_k=top_k), self.assertRaises(ValueError):
                scorer.search([], top_k=top_k)


class InvertedIndexTests(unittest.TestCase):
    def setUp(self) -> None:
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.records = [
            document("b", "alpha alpha beta"),
            document("a", "beta gamma"),
        ]

    def test_build_counts_terms_lengths_and_only_keeps_document_metadata(self) -> None:
        index = InvertedIndex.build(iter(self.records), str.split)
        self.assertEqual(
            index.postings,
            {"alpha": {"b": 2}, "beta": {"b": 1, "a": 1}, "gamma": {"a": 1}},
        )
        self.assertEqual(index.doc_lengths, {"b": 3, "a": 2})
        self.assertEqual(index.avg_doc_length, 2.5)
        self.assertEqual(
            index.documents,
            {
                record["_id"]: {"title": record["title"], "url": record["url"]}
                for record in self.records
            },
        )

    def test_round_trip_is_utf8_and_byte_identical_across_input_orders(self) -> None:
        first = InvertedIndex.build(self.records, str.split)
        second = InvertedIndex.build(reversed(self.records), str.split)
        first_path = self.root / "first.json"
        second_path = self.root / "second.json"
        metadata = {"tokenizer": "split", "corpus": {"sha256": "fixture", "size": 2}}
        first.save(first_path, metadata)
        second.save(second_path, {"corpus": {"size": 2, "sha256": "fixture"}, "tokenizer": "split"})

        self.assertEqual(first_path.read_bytes(), second_path.read_bytes())
        self.assertIn("ё", first_path.read_text(encoding="utf-8"))
        loaded = InvertedIndex.load(first_path)
        self.assertEqual(loaded.postings, first.postings)
        self.assertEqual(loaded.doc_lengths, first.doc_lengths)
        self.assertEqual(loaded.avg_doc_length, first.avg_doc_length)
        self.assertEqual(loaded.documents, first.documents)
        self.assertEqual(loaded.metadata, metadata)
        self.assertEqual(
            BM25(loaded).search(["alpha", "beta"], top_k=None),
            BM25(first).search(["alpha", "beta"], top_k=None),
        )
        # Successful publication must not leave the atomic-write temporary file.
        self.assertEqual({path.name for path in self.root.iterdir()}, {"first.json", "second.json"})

    def test_duplicate_and_invalid_ids_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            InvertedIndex.build([self.records[0], self.records[0]], str.split)
        for document_id in ("", " ", 3, None):
            with self.subTest(document_id=document_id), self.assertRaises(ValueError):
                InvertedIndex.build([{**self.records[0], "_id": document_id}], str.split)

    def test_empty_or_completely_untokenizable_corpora_are_rejected(self) -> None:
        for records in ([], [document("a", "")], [document("a", "   ")]):
            with self.subTest(records=records), self.assertRaises(ValueError):
                InvertedIndex.build(iter(records), str.split)
        with self.assertRaises(ValueError):
            InvertedIndex.build(self.records, lambda text: [])

    def test_loading_rejects_references_to_unknown_document_ids(self) -> None:
        path = self.root / "index.json"
        InvertedIndex.build(self.records, str.split).save(path, {})
        content = json.loads(path.read_text(encoding="utf-8"))
        content["postings"]["alpha"]["unknown-id"] = 1
        path.write_text(json.dumps(content), encoding="utf-8")
        with self.assertRaises(ValueError):
            InvertedIndex.load(path)

    def test_failed_save_preserves_the_published_file_and_cleans_up(self) -> None:
        path = self.root / "index.json"
        index = InvertedIndex.build(self.records, str.split)
        index.save(path, {"version": "valid"})
        published = path.read_bytes()
        with self.assertRaises(ValueError):
            index.save(path, {"invalid": math.nan})
        self.assertEqual(path.read_bytes(), published)
        self.assertEqual(index.metadata, {"version": "valid"})
        self.assertEqual([entry.name for entry in self.root.iterdir()], ["index.json"])

        content = json.loads(published)
        content["metadata"]["invalid"] = math.nan
        path.write_text(json.dumps(content), encoding="utf-8")
        with self.assertRaises(ValueError):
            InvertedIndex.load(path)

    def test_loading_rejects_missing_lengths_and_malformed_json(self) -> None:
        path = self.root / "index.json"
        InvertedIndex.build(self.records, str.split).save(path, {})
        content = json.loads(path.read_text(encoding="utf-8"))
        content["doc_lengths"].pop("a")
        path.write_text(json.dumps(content), encoding="utf-8")
        with self.assertRaises(ValueError):
            InvertedIndex.load(path)

        path.write_text("{broken JSON", encoding="utf-8")
        with self.assertRaises(ValueError):
            InvertedIndex.load(path)


if __name__ == "__main__":
    unittest.main()
