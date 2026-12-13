"""Offline tests for E5 input handling, cosine retrieval and index persistence."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

import torch

from src.retrieval.dense import DenseIndex, E5Encoder, dense_index, mean_pool


class DenseTests(unittest.TestCase):
    def test_pool_excludes_padding_and_normalizes_each_row(self):
        hidden = torch.tensor([[[3., 0.], [0., 4.], [99., 99.]],
                               [[0., -3.], [9., 8.], [9., 8.]]])
        mask = torch.tensor([[1, 1, 0], [1, 0, 0]])
        expected = torch.tensor([[0.6, 0.8], [0., -1.]])
        torch.testing.assert_close(mean_pool(hidden, mask), expected)

    def test_query_and_passage_prefixes_with_batching(self):
        encoder = E5Encoder.__new__(E5Encoder)
        encoder.config = {"batch_size": 1, "max_length": 512}
        encoder.device = "cpu"
        encoder.tokenizer = Mock()
        encoder.tokenizer.return_value.to.return_value = {"attention_mask": torch.ones(1, 2)}
        encoder.model = Mock()
        encoder.model.return_value.last_hidden_state = torch.ones(1, 2, 3)
        encoder.encode(["ssh"], is_query=True)
        vectors = encoder.encode(["first", "second"], is_query=False)
        self.assertEqual(vectors.shape, (2, 3))
        self.assertEqual([call.args[0] for call in encoder.tokenizer.call_args_list],
                         [["query: ssh"], ["passage: first"], ["passage: second"]])

    def test_cosine_scores_ties_and_cutoff(self):
        rows = torch.tensor([[-1., 0.], [0., 1.], [0., 1.], [0.6, 0.8]])
        index = DenseIndex(["a", "b", "c", "d"], rows, {})
        query = torch.tensor([0.6, 0.8])
        ranking = index.search(query, top_k=None)
        self.assertEqual([doc_id for doc_id, _ in ranking], ["d", "b", "c", "a"])
        for (_, score), expected in zip(ranking, [1., 0.8, 0.8, -0.6]):
            self.assertAlmostEqual(score, expected)
        self.assertEqual(index.search(query, top_k=2), ranking[:2])
        with self.assertRaises(ValueError):
            index.search(query, top_k=0)

    def test_index_preserves_ids_and_reuses_only_compatible_cache(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            corpus = root / "corpus.jsonl"
            docs = [{"_id": "1", "title": "Long title", "text": "a", "url": ""},
                    {"_id": "2", "title": "Short", "text": "b", "url": ""}]
            corpus.write_text("".join(json.dumps(doc) + "\n" for doc in docs), encoding="utf-8")
            encoder = Mock(config={"revision": "v1"}, device="cpu")
            encoder.encode.return_value = torch.eye(2)
            index = dense_index(root, corpus, encoder, build=True)
            encoder.encode.assert_called_once_with(["Short\n\nb", "Long title\n\na"], is_query=False)
            self.assertEqual(index.doc_ids, ["1", "2"])
            self.assertEqual(index.search(torch.tensor([1., 0.]), top_k=1), [("2", 1.)])
            cached = dense_index(root, corpus, encoder, build=False)
            torch.testing.assert_close(cached.embeddings, index.embeddings)
            encoder.encode.assert_called_once()

            encoder.config["revision"] = "v2"
            with self.assertRaisesRegex(ValueError, "stale"):
                dense_index(root, corpus, encoder, build=False)
            dense_index(root, corpus, encoder, build=True)
            self.assertEqual(encoder.encode.call_count, 2)
            corpus.write_text(corpus.read_text().replace("Long", "Changed"), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "stale"):
                dense_index(root, corpus, encoder, build=False)


if __name__ == "__main__":
    unittest.main()
