"""Pair scoring from lab2/lab2.ipynb and hw2/hw2.ipynb, with Lab 2 tie handling."""

import json
import math
from pathlib import Path

import torch

from src.data.dataset import UnixCorpusDataset
from src.data.prepare import download_file


class CrossEncoder:
    """Score only the first RRF candidates, using the query and full search text."""

    def __init__(self, root: Path, corpus: Path, device: str) -> None:
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.config = json.loads((root / "configs/rerank.json").read_text(encoding="utf-8"))
        for field in ("depth", "batch_size", "max_length"):
            if type(self.config[field]) is not int or self.config[field] <= 0:
                raise ValueError(f"Expected a positive integer for rerank {field}")
        model = self.config["model"]
        revision = self.config["revision"]
        directory = root / "artifacts/models" / model / revision
        for name, sha256 in self.config["files"].items():
            url = f"https://huggingface.co/{model}/resolve/{revision}/{name}"
            download_file(url, directory / name, sha256)

        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(directory, local_files_only=True)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            directory, local_files_only=True, use_safetensors=True
        ).eval().to(device)
        self.documents = {doc["_id"]: doc["search_text"] for doc in UnixCorpusDataset(corpus)}

    def rerank(
        self, query: str, candidates: list[tuple[str, float]]
    ) -> list[tuple[str, float]]:
        ids = [doc_id for doc_id, _ in candidates[:self.config["depth"]]]
        # Stable sort keeps the incoming RRF rank for ties, as in lab2/solution.py.
        return sorted(self.score_pairs(query, ids), key=lambda item: -item[1])

    @torch.inference_mode()
    def score_pairs(self, query: str, ids: list[str]) -> list[tuple[str, float]]:
        """One logit per pair, reusable across IVF settings for the same query."""
        size = self.config["batch_size"]
        scored = []
        for start in range(0, len(ids), size):
            batch = ids[start:start + size]
            inputs = self.tokenizer(
                [query] * len(batch), [self.documents[doc_id] for doc_id in batch],
                padding=True, truncation=True, max_length=self.config["max_length"],
                return_tensors="pt",
            ).to(self.device)
            scores = self.model(**inputs).logits.squeeze(-1).cpu().tolist()
            if not all(math.isfinite(score) for score in scores):
                raise ValueError("Non-finite cross-encoder score")
            scored.extend(zip(batch, scores, strict=True))
        return scored
