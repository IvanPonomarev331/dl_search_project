"""Ranking metrics adapted from the prior homework's ``hw1/solution.py``.

The original hand-written formulas are retained here without a runtime dependency
on that homework. Rankings contain document IDs or ``(document_id, score)`` pairs;
scores are ignored because the input order defines the ranking. Relevance comes
from a document-ID-to-grade mapping, with unjudged documents treated as grade 0.
"""

import math


def _doc_id(item):
    return item[0] if isinstance(item, (tuple, list)) else item


def ndcg_at_k(ranking, rels, k):
    """Return nDCG at ``k`` with exponential gains and logarithmic discounts."""
    ranked_ids = [_doc_id(item) for item in ranking[:k]]
    dcg = sum(
        (2 ** rels.get(doc_id, 0) - 1) / math.log2(rank + 1)
        for rank, doc_id in enumerate(ranked_ids, 1)
    )
    ideal = sorted(rels.values(), reverse=True)[:k]
    idcg = sum(
        (2 ** rel - 1) / math.log2(rank + 1)
        for rank, rel in enumerate(ideal, 1)
    )
    return dcg / idcg if idcg else 0.0


def average_precision(ranking, rels):
    """Return AP over the full ranking, counting grades of at least 1 as hits.

    The denominator includes every relevant document in ``rels``, including
    relevant documents absent from the ranking.
    """
    relevant_total = sum(rel >= 1 for rel in rels.values())
    if relevant_total == 0:
        return 0.0

    hits = 0
    total = 0.0
    for rank, item in enumerate(ranking, 1):
        if rels.get(_doc_id(item), 0) >= 1:
            hits += 1
            total += hits / rank
    return total / relevant_total


def reciprocal_rank(ranking, rels):
    """Return the reciprocal rank of the first document with grade at least 1."""
    for rank, item in enumerate(ranking, 1):
        if rels.get(_doc_id(item), 0) >= 1:
            return 1 / rank
    return 0.0


def evaluate_ranking(ranking, rels):
    """Return nDCG@10, AP, and RR for a single query's full ranking."""
    return {
        "nDCG@10": ndcg_at_k(ranking, rels, 10),
        "AP": average_precision(ranking, rels),
        "RR": reciprocal_rank(ranking, rels),
    }
