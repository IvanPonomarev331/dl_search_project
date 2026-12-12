import unittest

from src.retrieval.rrf import rrf


class RRFTests(unittest.TestCase):
    def test_shared_document_wins_before_output_is_truncated(self):
        rankings = [
            [("a", 900), ("shared", 1)],
            [("b", 0.9), ("shared", -0.5)],
        ]
        self.assertEqual(rrf(rankings, top_k=1), [("shared", 2 / 62)])
        self.assertEqual(
            rrf(rankings[::-1], top_k=None),
            [("shared", 2 / 62), ("a", 1 / 61), ("b", 1 / 61)],
        )

    def test_first_occurrence_per_list_and_original_ranks(self):
        rankings = [[("a", 5), ("a", 4), ("b", 3)], [("a", 0.5)]]
        self.assertEqual(rrf(rankings, k=0), [("a", 2.0), ("b", 1 / 3)])

    def test_default_depth_and_full_union(self):
        rankings = [[], [(str(i), 1.0) for i in range(12)]]
        self.assertEqual(len(rrf(rankings)), 10)
        self.assertEqual(len(rrf(rankings, top_k=None)), 12)
        self.assertEqual(rrf([]), [])
        self.assertEqual(rrf([[], []]), [])

    def test_invalid_parameters(self):
        for k in (-1, 1.5, True, None):
            with self.subTest(k=k), self.assertRaises(ValueError):
                rrf([], k=k)
        for top_k in (-1, 0, 1.5, True):
            with self.subTest(top_k=top_k), self.assertRaises(ValueError):
                rrf([], top_k=top_k)


if __name__ == "__main__":
    unittest.main()
