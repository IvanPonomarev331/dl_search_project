"""Verify IVF coarse clustering on small CPU tensors."""

import unittest

import torch

from src.retrieval.kmeans import centroid_scores, kmeans


class KMeansTests(unittest.TestCase):
    def test_scores_match_squared_distances_for_vectors_and_batches(self):
        x = torch.tensor([[1., 0.], [2., -1.]])
        centers = torch.tensor([[0., 0.], [1., 0.], [3., 1.]])
        expected = x.square().sum(1, keepdim=True) - torch.cdist(x, centers).square()
        torch.testing.assert_close(centroid_scores(x, centers), expected)
        torch.testing.assert_close(centroid_scores(x[1], centers), expected[1])

    def test_means_reproducibility_and_rng_isolation(self):
        x = torch.tensor([[0.], [1.], [2.], [10.], [11.]])
        original = x.clone()
        rng = torch.get_rng_state()
        centers, labels = kmeans(x, 2, seed=20260605, max_iter=10)
        torch.testing.assert_close(centers.flatten().sort().values, torch.tensor([1., 10.5]))
        for i in range(2):
            torch.testing.assert_close(centers[i], x[labels == i].mean(0))
        repeat = kmeans(x, 2, seed=20260605, max_iter=10)
        self.assertTrue(torch.equal(centers, repeat[0]))
        self.assertTrue(torch.equal(labels, repeat[1]))
        self.assertTrue(torch.equal(torch.get_rng_state(), rng))
        self.assertTrue(torch.equal(x, original))

    def test_final_assignment_after_one_update(self):
        x = torch.tensor([[0.], [1.], [2.], [10.], [11.]])
        centers, labels = kmeans(x, 2, seed=2, max_iter=1)
        self.assertTrue(torch.equal(labels, torch.cdist(x, centers).argmin(1)))

    def test_identical_points_allow_empty_cells_and_tie_by_id(self):
        x = torch.ones(4, 2)
        centers, labels = kmeans(x, 4, seed=123, max_iter=5)
        torch.testing.assert_close(centers, x)
        self.assertEqual(labels.tolist(), [0] * len(x))

    def test_invalid_inputs(self):
        x = torch.ones(2, 1)
        for data, nlist, steps in [
            (x, 0, 3), (x, 3, 3), (x, True, 2), (x, 1, 0), (x.flatten(), 1, 1),
            (x[:0], 1, 1), (x.long(), 1, 1), (torch.tensor([[float("nan")]]), 1, 1),
        ]:
            with self.subTest(data=data, nlist=nlist, steps=steps):
                with self.assertRaises(ValueError):
                    kmeans(data, nlist, seed=1, max_iter=steps)


if __name__ == "__main__":
    unittest.main()
