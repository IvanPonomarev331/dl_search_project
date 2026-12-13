"""IVF-Flat adapted from ivf_assign, ivf_search and rerank_exact in lab3/solution.py."""

import hashlib
import json
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

import torch

from src.data.prepare import file_sha256

from .dense import DenseIndex
from .kmeans import centroid_scores, kmeans


def _validate_depth(nlist, nprobe, n_docs):
    if type(nlist) is not int or not 1 <= nlist <= n_docs:
        raise ValueError("nlist must be between 1 and the number of documents")
    if type(nprobe) is not int or not 1 <= nprobe <= nlist:
        raise ValueError("nprobe must be between 1 and nlist")


@dataclass
class IVFIndex:
    """One posting per row of the shared, ID-sorted dense matrix."""

    dense: DenseIndex
    centroids: torch.Tensor
    postings: torch.Tensor
    offsets: torch.Tensor
    nprobe: int
    metadata: dict = field(default_factory=dict)

    def __post_init__(self):
        n = len(self.doc_ids)
        _validate_depth(self.nlist, self.nprobe, n)
        if (self.centroids.ndim != 2 or self.centroids.shape[1] != self.dense.embeddings.shape[1]
                or self.centroids.dtype != self.dense.embeddings.dtype
                or not torch.isfinite(self.centroids).all()):
            raise ValueError("Invalid IVF centroids")
        if (self.postings.dtype != torch.long or self.postings.shape != (n,)
                or not torch.equal(self.postings.sort().values, torch.arange(n))):
            raise ValueError("IVF postings must partition all document rows")
        if (self.offsets.dtype != torch.long or self.offsets.shape != (self.nlist + 1,)
                or self.offsets[0] != 0 or self.offsets[-1] != n
                or (self.offsets.diff() < 0).any()):
            raise ValueError("Invalid IVF posting offsets")

    @property
    def doc_ids(self):
        return self.dense.doc_ids

    @property
    def nlist(self):
        return len(self.centroids)

    @property
    def extra_bytes(self):
        return self.centroids.nbytes + self.postings.nbytes + self.offsets.nbytes

    def search_with_stats(self, query_vector: torch.Tensor, top_k: int | None = 10):
        """Return the ranking and the actual number of document dot products."""
        if top_k is not None and (type(top_k) is not int or top_k <= 0):
            raise ValueError("top_k must be a positive integer or None")
        if query_vector.shape != self.centroids.shape[1:] or not torch.isfinite(query_vector).all():
            raise ValueError("Invalid IVF query vector")
        coarse = centroid_scores(query_vector, self.centroids)
        cells = coarse.argsort(descending=True, stable=True)[:self.nprobe]
        rows = torch.cat([
            self.postings[self.offsets[i]:self.offsets[i + 1]] for i in cells.tolist()
        ])
        # Restore the global ID order before the stable score sort, even across cells.
        rows = rows.sort().values
        scores = self.dense.embeddings.index_select(0, rows) @ query_vector
        order = scores.argsort(descending=True, stable=True)[:top_k]
        ranking = [(self.doc_ids[i], s)
                   for i, s in zip(rows[order].tolist(), scores[order].tolist())]
        return ranking, len(rows)

    def search(self, query_vector: torch.Tensor, top_k: int | None = 10):
        return self.search_with_stats(query_vector, top_k)[0]


def ivf_index(
    root: Path, dense: DenseIndex, *, nlist: int | None = None,
    nprobe: int | None = None, build: bool
) -> IVFIndex:
    """Persist only coarse data. Changing nprobe does not require retraining."""
    config = json.loads((root / "configs/ivf.json").read_text(encoding="utf-8"))
    seed = json.loads((root / "configs/corpus.json").read_text(encoding="utf-8"))["seed"]
    nlist = config["nlist"] if nlist is None else nlist
    nprobe = config["nprobe"] if nprobe is None else nprobe
    _validate_depth(nlist, nprobe, len(dense.doc_ids))
    matrix = dense.embeddings.detach().contiguous()
    metadata = {
        "nlist": nlist, "seed": seed, "max_iter": config["max_iter"],
        "vectors_sha256": hashlib.sha256(matrix.numpy()).hexdigest(),
        "doc_ids_sha256": hashlib.sha256(json.dumps(dense.doc_ids).encode()).hexdigest(),
        "ivf_code_sha256": file_sha256(Path(__file__)),
        "kmeans_code_sha256": file_sha256(Path(__file__).with_name("kmeans.py")),
    }
    path = root / "artifacts/index" / f"ivf_{nlist}.pt"
    if path.exists():
        saved = torch.load(path, map_location="cpu", weights_only=True)
        if saved["metadata"] == metadata and len(saved["centroids"]) == nlist:
            return IVFIndex(dense=dense, nprobe=nprobe, **saved)
    if not build:
        raise ValueError(f"Missing or stale IVF index. Run: python main.py build-ivf --nlist {nlist}")

    print(f"Training IVF with {nlist} cells on {len(matrix)} vectors", flush=True)
    centers, labels = kmeans(matrix, nlist, seed=seed, max_iter=config["max_iter"])
    # All rows of cell i occupy postings[offsets[i]:offsets[i+1]].
    counts = torch.bincount(labels, minlength=nlist)
    saved = {
        "centroids": centers,
        "postings": labels.argsort(stable=True),
        "offsets": torch.cat([counts.new_zeros(1), counts.cumsum(0)]),
        "metadata": metadata,
    }
    index = IVFIndex(dense=dense, nprobe=nprobe, **saved)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        staged = Path(tmp) / path.name
        torch.save(saved, staged)
        staged.replace(path)
    return index
