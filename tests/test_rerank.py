"""Offline cross-encoder checks with synthetic per-pair logits."""

import unittest
from unittest.mock import Mock, call

import torch

from src.retrieval.rerank import CrossEncoder


class CrossEncoderTests(unittest.TestCase):
    def setUp(self):
        self.ce = CrossEncoder.__new__(CrossEncoder)
        self.ce.config = {"depth": 3, "batch_size": 2, "max_length": 512}
        self.ce.device = "cpu"
        self.ce.documents = {"b": "B\n\nbody", "a": "A", "c": "C"}
        self.ce.tokenizer = Mock()
        self.ce.tokenizer.return_value.to.return_value = {}
        self.ce.model = Mock()

    def test_depth_batching_and_stable_ties(self):
        self.ce.model.side_effect = [
            Mock(logits=torch.tensor([[-2.], [-2.]])),
            Mock(logits=torch.tensor([[3.]])),
        ]
        candidates = [("b", 8.), ("a", 7.), ("c", 1.), ("outside", 0.)]
        ranked = self.ce.rerank("why?", candidates)
        self.assertEqual(ranked, [("c", 3.), ("b", -2.), ("a", -2.)])
        options = dict(padding=True, truncation=True, max_length=512, return_tensors="pt")
        self.assertEqual(self.ce.tokenizer.call_args_list, [
            call(["why?", "why?"], ["B\n\nbody", "A"], **options),
            call(["why?"], ["C"], **options),
        ])

    def test_empty_and_invalid_scores(self):
        self.assertEqual(self.ce.rerank("query", []), [])
        self.ce.model.assert_not_called()
        self.ce.model.return_value.logits = torch.tensor([[float("nan")]])
        with self.assertRaisesRegex(ValueError, "Non-finite"):
            self.ce.rerank("query", [("a", 1.)])
