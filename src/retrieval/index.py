"""A small inverted index adapted from the author's retrieval coursework.

Source: ``lab1/lab.ipynb`` cell 2 and ``hw1/hw1.ipynb`` cells 2 and 8
(zero-based cell indices). The original Counter-based postings and token-count
document lengths are retained; persistence and document metadata are added here.
"""

import json
import math
import os
import tempfile
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key in index: {key!r}")
        result[key] = value
    return result


def _reject_json_constant(value: str) -> None:
    raise ValueError(f"Invalid numeric constant in index JSON: {value}")


@dataclass
class InvertedIndex:
    """Store term frequencies and display fields without document text."""

    postings: dict[str, dict[str, int]]
    doc_lengths: dict[str, int]
    avg_doc_length: float
    documents: dict[str, dict[str, str]]
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def doc_count(self) -> int:
        return len(self.doc_lengths)

    @classmethod
    def build(
        cls,
        documents: Iterable[Mapping[str, str]],
        tokenizer: Callable[[str], Iterable[str]],
    ) -> "InvertedIndex":
        """Build the homework's ``term -> {document_id: tf}`` index once."""
        postings = defaultdict(dict)
        doc_lengths = {}
        document_metadata = {}
        for document in documents:
            if not isinstance(document, Mapping):
                raise ValueError("Each document must be a mapping")
            for name in ("_id", "title", "url", "search_text"):
                if not isinstance(document.get(name), str):
                    raise ValueError(f"Document field {name!r} must be a string")
            doc_id = document["_id"]
            if not doc_id.strip():
                raise ValueError("Document ID must not be empty")
            if doc_id in doc_lengths:
                raise ValueError(f"Duplicate document ID: {doc_id!r}")
            counts = Counter(tokenizer(document["search_text"]))
            if any(not isinstance(term, str) or not term for term in counts):
                raise ValueError("Tokenizer must produce nonempty string tokens")
            doc_lengths[doc_id] = sum(counts.values())
            document_metadata[doc_id] = {
                "title": document["title"],
                "url": document["url"],
            }
            for term, frequency in counts.items():
                postings[term][doc_id] = frequency

        if not doc_lengths:
            raise ValueError("Cannot build an inverted index from an empty corpus")
        total_length = sum(doc_lengths.values())
        if total_length == 0:
            raise ValueError("Cannot build an inverted index: the corpus has no tokens")
        return cls(
            postings=dict(postings),
            doc_lengths=doc_lengths,
            avg_doc_length=total_length / len(doc_lengths),
            documents=document_metadata,
        )

    def save(self, path: str | Path, metadata: dict[str, Any]) -> None:
        """Atomically save deterministic UTF-8 JSON, including its provenance."""
        if not isinstance(metadata, dict):
            raise ValueError("Index metadata must be a JSON object")
        payload = {
            "schema_version": 1,
            "postings": self.postings,
            "doc_lengths": self.doc_lengths,
            "avg_doc_length": self.avg_doc_length,
            "documents": self.documents,
            "metadata": metadata,
        }
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary_path = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                newline="\n",
                dir=destination.parent,
                prefix=f".{destination.name}.",
                suffix=".tmp",
                delete=False,
            ) as output:
                temporary_path = Path(output.name)
                json.dump(
                    payload,
                    output,
                    ensure_ascii=False,
                    sort_keys=True,
                    separators=(",", ":"),
                    allow_nan=False,
                )
                output.write("\n")
            os.replace(temporary_path, destination)
        finally:
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)
        self.metadata = metadata.copy()

    @classmethod
    def load(cls, path: str | Path) -> "InvertedIndex":
        """Load JSON and reject inconsistent document IDs or term counts."""
        try:
            with Path(path).open(encoding="utf-8") as source:
                payload = json.load(
                    source,
                    object_pairs_hook=_unique_object,
                    parse_constant=_reject_json_constant,
                )
        except json.JSONDecodeError as error:
            raise ValueError(f"Invalid index JSON: {error.msg}") from error

        if not isinstance(payload, dict) or type(payload.get("schema_version")) is not int:
            raise ValueError("Invalid index schema")
        if payload["schema_version"] != 1:
            raise ValueError("Unsupported index schema version")
        for name in ("postings", "doc_lengths", "documents", "metadata"):
            if not isinstance(payload.get(name), dict):
                raise ValueError(f"Invalid index field: {name}")

        lengths = payload["doc_lengths"]
        documents = payload["documents"]
        if not lengths or set(lengths) != set(documents):
            raise ValueError("Index document IDs and lengths do not match")
        for doc_id, length in lengths.items():
            if not doc_id.strip() or type(length) is not int or length < 0:
                raise ValueError(f"Invalid document ID or length: {doc_id!r}")
            fields = documents[doc_id]
            if not isinstance(fields, dict) or set(fields) != {"title", "url"}:
                raise ValueError(f"Invalid document metadata: {doc_id!r}")
            if any(not isinstance(value, str) for value in fields.values()):
                raise ValueError(f"Invalid document metadata: {doc_id!r}")

        total_length = sum(lengths.values())
        average = payload.get("avg_doc_length")
        if (
            total_length == 0
            or isinstance(average, bool)
            or not isinstance(average, (int, float))
            or not math.isfinite(average)
            or not math.isclose(average, total_length / len(lengths), rel_tol=1e-12)
        ):
            raise ValueError("Invalid average document length")

        counted_lengths = dict.fromkeys(lengths, 0)
        for term, posting in payload["postings"].items():
            if not term or not isinstance(posting, dict) or not posting:
                raise ValueError(f"Invalid posting list for term {term!r}")
            for doc_id, frequency in posting.items():
                if doc_id not in lengths:
                    raise ValueError(f"Posting references unknown document ID: {doc_id!r}")
                if type(frequency) is not int or frequency <= 0:
                    raise ValueError(f"Invalid term frequency for document {doc_id!r}")
                counted_lengths[doc_id] += frequency
        if counted_lengths != lengths:
            raise ValueError("Posting term counts do not match document lengths")

        return cls(
            postings=payload["postings"],
            doc_lengths=lengths,
            avg_doc_length=float(average),
            documents=documents,
            metadata=payload["metadata"],
        )
