import math
import unittest

from src.evaluation import (
    average_precision,
    evaluate_ranking,
    ndcg_at_k,
    reciprocal_rank,
)


class RankingMetricsTest(unittest.TestCase):
    def test_ndcg_uses_exponential_graded_gains(self):
        rels = {"high": 2, "low": 1, "irrelevant": 0}

        # Grades 1, 0, 2 have gains 1, 0, 3. The ideal grades are 2, 1, 0.
        dcg = 1 + 3 / 2
        ideal_dcg = 3 + 1 / math.log2(3)
        self.assertAlmostEqual(
            ndcg_at_k(["low", "irrelevant", "high"], rels, 3),
            dcg / ideal_dcg,
        )
        self.assertEqual(ndcg_at_k(["high", "low"], rels, 2), 1.0)

    def test_ndcg_ideal_includes_relevant_documents_missing_from_ranking(self):
        self.assertAlmostEqual(ndcg_at_k(["low"], {"low": 1, "high": 2}, 1), 1 / 3)

    def test_average_precision_counts_all_relevant_documents(self):
        rels = {"first": 2, "second": 1, "missing": 1, "zero": 0}
        ranking = ["unknown", "first", "zero", "second"]

        # Precision at the two hits is 1/2 and 2/4; one positive is missed.
        self.assertAlmostEqual(average_precision(ranking, rels), (1 / 2 + 2 / 4) / 3)

    def test_reciprocal_rank_uses_first_binary_relevant_document(self):
        rels = {"zero": 0, "first": 1, "later": 2}
        self.assertEqual(reciprocal_rank(["unknown", "zero", "first", "later"], rels), 1 / 3)
        self.assertEqual(reciprocal_rank(["unknown", "zero"], rels), 0.0)

    def test_scored_pairs_and_ids_produce_same_metrics(self):
        ids = ["unknown", "low", "high"]
        rels = {"low": 1, "high": 2, "missing": 1}
        scored = [(doc_id, 100 - position) for position, doc_id in enumerate(ids)]

        self.assertEqual(evaluate_ranking(scored, rels), evaluate_ranking(ids, rels))
        self.assertEqual(
            evaluate_ranking([[doc_id, -1.0] for doc_id in ids], rels),
            evaluate_ranking(ids, rels),
        )

    def test_evaluate_ranking_limits_ndcg_but_keeps_full_ap_and_rr(self):
        ranking = [f"unknown-{position}" for position in range(10)] + ["hit"]
        self.assertEqual(
            evaluate_ranking(ranking, {"hit": 1}),
            {"nDCG@10": 0.0, "AP": 1 / 11, "RR": 1 / 11},
        )

    def test_empty_inputs_and_no_positive_judgments(self):
        for ranking, rels in [
            ([], {}),
            ([], {"hit": 1}),
            (["unknown"], {}),
            (["zero", "unknown"], {"zero": 0}),
        ]:
            with self.subTest(ranking=ranking, rels=rels):
                self.assertEqual(
                    evaluate_ranking(ranking, rels),
                    {"nDCG@10": 0.0, "AP": 0.0, "RR": 0.0},
                )


if __name__ == "__main__":
    unittest.main()
