"""Hand-written BM25 adapted from the author's lab and homework.

Sources: ``lab1/lab.ipynb`` cell 3 and ``hw1/hw1.ipynb`` cells 3 and 8
(zero-based cell indices). IDF is log(1 + (N - df + 0.5)/(df + 0.5));
the defaults are k1=1.5 and b=0.75. Repeated query tokens retain their linear
contribution from the original implementation.
"""

import heapq
import math
from collections import Counter, defaultdict
from collections.abc import Sequence
from numbers import Real

from .index import InvertedIndex


class BM25:
    """Rank only documents sharing a query token with the inverted index."""

    def __init__(self, index: InvertedIndex, k1: float = 1.5, b: float = 0.75) -> None:
        if (
            isinstance(k1, bool)
            or not isinstance(k1, Real)
            or not math.isfinite(k1)
            or k1 <= 0
        ):
            raise ValueError("k1 must be a finite number greater than zero")
        if (
            isinstance(b, bool)
            or not isinstance(b, Real)
            or not math.isfinite(b)
            or not 0 <= b <= 1
        ):
            raise ValueError("b must be a finite number between zero and one")
        self.index = index
        self.k1 = float(k1)
        self.b = float(b)
        self._idf = {
            term: math.log(1 + (index.doc_count - len(posting) + 0.5) / (len(posting) + 0.5))
            for term, posting in index.postings.items()
        }
        # Scale the numerator and denominator equally to avoid overflow for
        # large finite k1 while retaining the homework's saturation formula.
        scale = max(1.0, self.k1)
        self._tf_scale = 1.0 / scale
        self._numerator = (self.k1 + 1) / scale
        self._length_penalty = {
            doc_id: (self.k1 / scale)
            * (1 - self.b + self.b * length / index.avg_doc_length)
            for doc_id, length in index.doc_lengths.items()
        }

    def search(
        self, query_tokens: Sequence[str], top_k: int | None = 10
    ) -> list[tuple[str, float]]:
        """Return positive scores ordered by decreasing score, then ID."""
        if top_k is not None and (type(top_k) is not int or top_k <= 0):
            raise ValueError("top_k must be a positive integer or None")
        scores = defaultdict(float)
        for term, query_frequency in Counter(query_tokens).items():
            posting = self.index.postings.get(term)
            if not posting:
                continue
            weight = self._idf[term] * query_frequency
            for doc_id, frequency in posting.items():
                saturation = frequency * self._numerator / (
                    frequency * self._tf_scale + self._length_penalty[doc_id]
                )
                scores[doc_id] += weight * saturation

        candidates = ((doc_id, score) for doc_id, score in scores.items() if score > 0)
        order = lambda item: (-item[1], item[0])
        if top_k is None:
            return sorted(candidates, key=order)
        return heapq.nsmallest(top_k, candidates, key=order)
