import unittest

from src.evaluation.significance import paired_randomization


class PairedRandomizationTests(unittest.TestCase):
    def test_exact_two_sided_with_zero_difference(self):
        base = {"a": 0.1, "b": 0.5, "c": 0.4, "d": 0.8}
        run = {"d": 0.8, "c": 0.7, "b": 0.6, "a": 0.3}
        result = paired_randomization(base, run, seed=7)
        self.assertEqual(result["mode"], "exact")
        self.assertEqual(result["queries"], 4)
        self.assertEqual(result["nonzero_pairs"], 3)
        self.assertEqual(result["permutations"], 8)
        self.assertEqual(result["p_value"], 2 / 8)
        self.assertAlmostEqual(result["mean_delta"], 0.15)
        reverse = paired_randomization(run, base, seed=7)
        self.assertEqual(reverse["p_value"], result["p_value"])
        self.assertAlmostEqual(reverse["mean_delta"], -0.15)

    def test_tied_scores_and_floating_point_cancellation(self):
        base = {"a": 0., "b": 0., "c": 0.3}
        tied = paired_randomization(base, base, seed=42)
        self.assertEqual((tied["p_value"], tied["permutations"]), (1., 1))
        run = {"a": 0.1, "b": 0.2, "c": 0.}
        self.assertEqual(paired_randomization(base, run, seed=42)["p_value"], 1.)

    def test_twenty_nonzero_pairs_use_exact_distribution(self):
        base = {str(i): 0. for i in range(20)}
        result = paired_randomization(base, dict.fromkeys(base, 1.), seed=1)
        self.assertEqual(result["permutations"], 2**20)
        self.assertEqual(result["p_value"], 2 / 2**20)

    def test_monte_carlo_is_seeded_and_aligns_by_id(self):
        base = {str(i): 0.4 for i in range(30)}
        run = {str(i): i / 31 for i in range(30)}
        result = paired_randomization(base, run, seed=20260605, samples=1000)
        reordered = paired_randomization(dict(reversed(base.items())), run,
                                         seed=20260605, samples=1000)
        self.assertEqual(result, reordered)
        self.assertEqual(result["mode"], "monte_carlo")
        self.assertEqual(result["permutations"], 1000)
        self.assertGreater(result["p_value"], 0.)
        self.assertLess(result["p_value"], 1.)
        extreme = paired_randomization(base, dict.fromkeys(base, 1.), seed=1, samples=99)
        self.assertEqual(extreme["p_value"], 1 / 100)

    def test_rejects_unpaired_or_nonfinite_scores_and_invalid_parameters(self):
        valid = {"a": 0.}
        for base, run in [({}, {}), (valid, {"b": 0.}), ({"": 0.}, {"": 0.}),
                          (valid, {"a": float("nan")}), ({"a": float("inf")}, valid)]:
            with self.assertRaises(ValueError):
                paired_randomization(base, run, seed=1)
        for seed, samples in [(-1, 5), (1, 0), (1, 1.5)]:
            with self.assertRaises(ValueError):
                paired_randomization(valid, valid, seed=seed, samples=samples)
