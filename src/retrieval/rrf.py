"""Reciprocal rank fusion adapted from rrf_fuse in hw1/solution.py."""

from collections import defaultdict
from collections.abc import Sequence


def rrf(
    rankings: Sequence[Sequence[tuple[str, float]]],
    *,
    k: int = 60,
    top_k: int | None = 10,
) -> list[tuple[str, float]]:
    """Fuse the supplied rankings by one-based position, ignoring raw scores.

    Only the first occurrence of a document in each ranking contributes.
    Input depth is chosen by the caller. top_k limits the fused output.
    """
    if type(k) is not int or k < 0:
        raise ValueError("k must be a nonnegative integer")
    if top_k is not None and (type(top_k) is not int or top_k <= 0):
        raise ValueError("top_k must be a positive integer or None")

    scores = defaultdict(float)
    for ranking in rankings:
        seen = set()
        for rank, (doc_id, _) in enumerate(ranking, start=1):
            if doc_id not in seen:
                scores[doc_id] += 1 / (k + rank)
                seen.add(doc_id)
    fused = sorted(scores.items(), key=lambda item: (-item[1], item[0]))
    return fused[:top_k]
