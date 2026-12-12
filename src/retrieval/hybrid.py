"""Generate aligned BM25, E5, RRF and optional cross-encoder runs."""

from dataclasses import dataclass

from .bm25 import BM25
from .dense import DenseIndex, E5Encoder
from .ivf import IVFIndex
from .rerank import CrossEncoder
from .rrf import rrf
from .tokenizer import tokenize


@dataclass
class Hybrid:
    bm25: BM25
    encoder: E5Encoder
    dense: DenseIndex | IVFIndex
    k: int
    depth: int
    reranker: CrossEncoder | None = None

    def __post_init__(self):
        if type(self.depth) is not int or self.depth < 10:
            raise ValueError("RRF depth must be an integer of at least 10")
        if sorted(self.bm25.index.documents) != self.dense.doc_ids:
            raise ValueError("BM25 and dense indexes cover different documents")

    def rankings(self, texts: list[str], top_k: int | None = 10):
        """Truncate the results only after fusion and optional reranking."""
        if top_k is not None and (type(top_k) is not int or top_k <= 0):
            raise ValueError("top_k must be a positive integer or None")
        limit = None if top_k is None else max(top_k, self.depth)
        vectors = self.encoder.encode(texts, is_query=True)
        for text, vector in zip(texts, vectors, strict=True):
            lexical = self.bm25.search(tokenize(text), top_k=limit)
            semantic = self.dense.search(vector, top_k=limit)
            fused = rrf([lexical[:self.depth], semantic[:self.depth]], k=self.k, top_k=None)
            runs = {"bm25": lexical[:top_k], "dense": semantic[:top_k], "rrf": fused[:top_k]}
            if self.reranker is not None:
                runs["rerank"] = self.reranker.rerank(text, fused)[:top_k]
            yield runs
