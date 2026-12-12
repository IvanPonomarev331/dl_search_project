"""An inverted index and BM25 scoring adapted from Lab 1."""

import gzip
import heapq
import io
import json
import math
import re
import tempfile
import zlib
from collections import Counter
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Self, TypedDict


K1 = 1.5
B = 0.75
INDEX_VERSION = 1

WORD = re.compile(r"[^\W_]+")
UNIX_LITERAL = re.compile(
    r"""
    (?<![\w./-])
    (?:
        (?:/[\w.+-]*[\w+-])+
        | --?[A-Za-z0-9][A-Za-z0-9_-]*
    )
    """,
    re.VERBOSE,
)


def tokenize(text: str) -> list[str]:
    """Keep Lab 1's word tokens and add case-sensitive paths and flags."""
    return WORD.findall(text.lower()) + UNIX_LITERAL.findall(text)


class IndexedDocument(TypedDict):
    title: str
    url: str
    length: int


class BM25Index:
    def __init__(
        self,
        postings: dict[str, dict[str, int]],
        documents: dict[str, IndexedDocument],
    ) -> None:
        self.postings = postings
        self.documents = documents
        self.average_length = (
            sum(document["length"] for document in documents.values()) / len(documents)
            if documents
            else 0.0
        )

    @classmethod
    def build(cls, records: Iterable[Mapping[str, str]]) -> Self:
        """Index the document IDs and search_text provided by UnixCorpusDataset."""
        postings: dict[str, dict[str, int]] = {}
        documents: dict[str, IndexedDocument] = {}
        for record in records:
            doc_id = record["_id"]
            if doc_id in documents:
                raise ValueError(f"Duplicate document ID: {doc_id}")
            terms = tokenize(record["search_text"])
            documents[doc_id] = {
                "title": record["title"],
                "url": record["url"],
                "length": len(terms),
            }
            for term, frequency in Counter(terms).items():
                postings.setdefault(term, {})[doc_id] = frequency
        return cls(postings, documents)

    def search(self, query: str, limit: int = 10) -> list[tuple[str, float]]:
        """Return matching document IDs and scores in descending rank order."""
        if limit < 1:
            raise ValueError("Result limit must be at least 1")
        scores: dict[str, float] = {}
        for term in sorted(set(tokenize(query))):
            term_postings = self.postings.get(term)
            if not term_postings:
                continue
            document_frequency = len(term_postings)
            idf = math.log1p(
                (len(self.documents) - document_frequency + 0.5)
                / (document_frequency + 0.5)
            )
            for doc_id, frequency in term_postings.items():
                length_ratio = self.documents[doc_id]["length"] / self.average_length
                normalization = K1 * (1 - B + B * length_ratio)
                contribution = idf * (K1 + 1) * frequency / (frequency + normalization)
                scores[doc_id] = scores.get(doc_id, 0.0) + contribution
        return heapq.nsmallest(limit, scores.items(), key=lambda item: (-item[1], item[0]))

    def save(self, path: Path) -> None:
        """Replace the previous index only after the new file is complete."""
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=path.parent) as directory:
            staged = Path(directory) / path.name
            with gzip.GzipFile(staged, mode="wb", mtime=0) as compressed:
                with io.TextIOWrapper(compressed, encoding="utf-8") as stream:
                    json.dump(
                        {
                            "version": INDEX_VERSION,
                            "documents": self.documents,
                            "postings": self.postings,
                        },
                        stream,
                        ensure_ascii=False,
                        separators=(",", ":"),
                    )
            staged.replace(path)

    @classmethod
    def load(cls, path: Path) -> Self:
        try:
            with gzip.open(path, mode="rt", encoding="utf-8") as stream:
                payload = json.load(stream)
        except (
            EOFError, gzip.BadGzipFile, UnicodeDecodeError, json.JSONDecodeError, zlib.error
        ) as error:
            raise ValueError(
                f"Cannot read BM25 index at {path}. Run build-index again."
            ) from error
        if not isinstance(payload, dict) or payload.get("version") != INDEX_VERSION:
            raise ValueError(f"Unsupported BM25 index at {path}. Run build-index again.")
        documents = payload.get("documents")
        postings = payload.get("postings")
        if not isinstance(documents, dict) or not isinstance(postings, dict):
            raise ValueError(f"Invalid BM25 index at {path}. Run build-index again.")
        return cls(postings, documents)
