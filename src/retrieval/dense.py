"""E5 bi-encoder and exact cosine retrieval over the Unix corpus."""

import json
import tempfile
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F

from src.data.dataset import UnixCorpusDataset
from src.data.loader import create_corpus_loader
from src.data.prepare import download_file, file_sha256


def mean_pool(hidden: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Average non-padding tokens only, then L2-normalize each row."""
    weights = mask.unsqueeze(-1)
    return F.normalize((hidden * weights).sum(1) / weights.sum(1).clamp(min=1), dim=1)


class E5Encoder:
    def __init__(self, root: Path) -> None:
        from transformers import AutoModel, AutoTokenizer

        self.config = json.loads((root / "configs/dense.json").read_text(encoding="utf-8"))
        model = self.config["model"]
        revision = self.config["revision"]
        directory = root / "artifacts/models" / model / revision
        for name, sha256 in self.config["files"].items():
            url = f"https://huggingface.co/{model}/resolve/{revision}/{name}"
            download_file(url, directory / name, sha256)

        self.device = "cpu"
        if torch.cuda.is_available():
            self.device = "cuda"
        elif torch.backends.mps.is_available():
            self.device = "mps"
        self.tokenizer = AutoTokenizer.from_pretrained(directory, local_files_only=True)
        self.model = AutoModel.from_pretrained(
            directory, local_files_only=True, use_safetensors=True
        ).eval().to(self.device)

    @torch.inference_mode()
    def encode(self, texts: list[str], *, is_query: bool) -> torch.Tensor:
        prefix = "query: " if is_query else "passage: "
        size = self.config["batch_size"]
        vectors = []
        for start in range(0, len(texts), size):
            inputs = self.tokenizer(
                [prefix + text for text in texts[start:start + size]],
                max_length=self.config["max_length"], padding=True,
                truncation=True, return_tensors="pt",
            ).to(self.device)
            hidden = self.model(**inputs).last_hidden_state
            vectors.append(mean_pool(hidden, inputs["attention_mask"]).cpu())
        return torch.cat(vectors)


@dataclass
class DenseIndex:
    # Rows are sorted by ID so a stable sort also breaks ties by ID.
    doc_ids: list[str]
    embeddings: torch.Tensor
    metadata: dict

    def __post_init__(self):
        if not self.doc_ids or self.doc_ids != sorted(set(self.doc_ids)):
            raise ValueError("Expected unique document IDs in ascending order")
        if self.embeddings.ndim != 2 or len(self.embeddings) != len(self.doc_ids):
            raise ValueError("Dense index rows must match document IDs")
        norms = self.embeddings.norm(dim=1)
        if not torch.allclose(norms, torch.ones_like(norms), atol=1e-4):
            raise ValueError("Expected finite, unit-length document embeddings")

    def search(self, query_vector: torch.Tensor, top_k: int | None = 10):
        if top_k is not None and (type(top_k) is not int or top_k <= 0):
            raise ValueError("top_k must be a positive integer or None")
        if query_vector.shape != self.embeddings.shape[1:] or not torch.isfinite(query_vector).all():
            raise ValueError("Invalid dense query vector")
        scores = self.embeddings @ query_vector
        indices = scores.argsort(descending=True, stable=True)[:top_k]
        return [(self.doc_ids[i], score)
                for i, score in zip(indices.tolist(), scores[indices].tolist())]


def dense_index(root: Path, corpus: Path, encoder: E5Encoder, *, build: bool) -> DenseIndex:
    """Reuse a compatible index, or build it when explicitly allowed."""
    path = root / "artifacts/index/dense.pt"
    fingerprint = {
        "corpus_sha256": file_sha256(corpus),
        "dataset_code_sha256": file_sha256(Path(__file__).parents[1] / "data/dataset.py"),
        "encoder_code_sha256": file_sha256(Path(__file__)),
        "config": encoder.config,
    }
    if path.exists():
        saved = torch.load(path, map_location="cpu", weights_only=True)
        if saved["metadata"]["fingerprint"] == fingerprint:
            return DenseIndex(**saved)
    if not build:
        raise ValueError("Missing or stale dense index. Run: python main.py build-dense")

    dataset = UnixCorpusDataset(corpus)
    doc_ids = []
    vectors = []
    # Group similarly sized texts within each loader batch to reduce padding in E5.
    loader = create_corpus_loader(dataset, batch_size=2048)
    for batch in loader:
        rows = sorted(zip(batch["_id"], batch["search_text"]), key=lambda item: len(item[1]))
        doc_ids.extend(doc_id for doc_id, _ in rows)
        vectors.append(encoder.encode([text for _, text in rows], is_query=False))
        print(f"Encoded on {encoder.device}: {len(doc_ids)}/{len(dataset)}", flush=True)

    order = sorted(range(len(doc_ids)), key=doc_ids.__getitem__)
    index = DenseIndex(
        [doc_ids[i] for i in order], torch.cat(vectors)[order],
        {"fingerprint": fingerprint, "device": encoder.device},
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        staged = Path(tmp) / path.name
        torch.save(vars(index), staged)
        staged.replace(path)
    return index
