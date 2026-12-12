"""Offline IVF search and cache checks against a small exact index."""

import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import torch

from src.retrieval.dense import DenseIndex
from src.retrieval.ivf import IVFIndex, ivf_index


class IVFTests(unittest.TestCase):
    def setUp(self):
        rows = torch.tensor([[.6, .8], [.6, -.8], [1., 0.], [-1., 0.], [.6, .8]])
        self.dense = DenseIndex(list("abcde"), rows, {})
        self.query = torch.tensor([1., 0.])

    def index(self, nprobe):
        # Cell 1 is closest in L2, though cell 0 has the larger dot product.
        return IVFIndex(
            self.dense, torch.tensor([[.6, .8], [.5, 0.], [-1., 0.]]),
            torch.tensor([0, 4, 1, 2, 3]), torch.tensor([0, 2, 4, 5]), nprobe,
        )

    def test_scans_selected_cells_and_counts_before_cutoff(self):
        hits, scanned = self.index(1).search_with_stats(self.query, top_k=1)
        self.assertEqual(hits, [("c", 1.)])
        self.assertEqual(scanned, 2)
        hits, scanned = self.index(2).search_with_stats(self.query, top_k=None)
        self.assertEqual(scanned, 4)
        # Ties between cells must follow document ID, not probe order.
        self.assertEqual([doc for doc, _ in hits], ["c", "a", "b", "e"])
        self.assertEqual(self.index(2).search(self.query, top_k=2), hits[:2])

    def test_full_probe_matches_exact_including_negative_scores(self):
        index = self.index(3)
        for query in self.dense.embeddings:
            hits, scanned = index.search_with_stats(query, top_k=None)
            self.assertEqual(scanned, len(self.dense.doc_ids))
            self.assertEqual(hits, self.dense.search(query, top_k=None))

    def test_invalid_probe_count(self):
        for value in (0, -1, 4, True, 1.5):
            with self.subTest(nprobe=value), self.assertRaises(ValueError):
                self.index(value).search(self.query)

    def test_empty_cell_and_invalid_partitions(self):
        index = self.index(1)
        empty = replace(index, offsets=torch.tensor([0, 2, 2, 5]))
        self.assertEqual(empty.search_with_stats(self.query), ([], 0))
        with self.assertRaises(ValueError):
            replace(index, postings=torch.tensor([0, 0, 1, 2, 3]))
        with self.assertRaises(ValueError):
            replace(index, offsets=torch.tensor([0, 3, 2, 5]))

    def test_cache_tracks_vectors_but_not_probe_count(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            configs = root / "configs"
            configs.mkdir()
            (configs / "corpus.json").write_text('{"seed":20260605}')
            (configs / "ivf.json").write_text('{"nlist":2,"nprobe":1,"max_iter":10}')
            built = ivf_index(root, self.dense, build=True)
            # Two float32 centers with two coordinates, five IDs and three int64 offsets.
            self.assertEqual(built.extra_bytes, 2 * 2 * 4 + (5 + 3) * 8)
            self.assertEqual(sorted(built.postings.tolist()), list(range(5)))
            self.assertEqual(built.offsets[0].item(), 0)
            self.assertEqual(built.offsets[-1].item(), 5)
            with patch("src.retrieval.ivf.kmeans") as train:
                cached = ivf_index(root, self.dense, build=False)
                self.assertEqual(cached.search(self.query), built.search(self.query))
                full = ivf_index(root, self.dense, nprobe=2, build=True)
                self.assertEqual(full.search(self.query), self.dense.search(self.query))
                train.assert_not_called()
            changed = DenseIndex(self.dense.doc_ids, self.dense.embeddings.roll(1, 0), {})
            with self.assertRaises(ValueError):
                ivf_index(root, changed, build=False)


if __name__ == "__main__":
    unittest.main()
