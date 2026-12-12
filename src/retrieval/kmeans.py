"""CPU Lloyd clustering and squared Euclidean cell selection for Lab 3 IVF."""

import torch


def centroid_scores(x: torch.Tensor, centroids: torch.Tensor) -> torch.Tensor:
    """Return ‖x‖² − ‖x − c‖² for each centroid c, for one vector or a matrix."""
    return (x @ centroids.T).mul_(2).sub_(centroids.square().sum(dim=1))


@torch.no_grad()
def kmeans(
    x: torch.Tensor, nlist: int, *, seed: int, max_iter: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fit centroids and return nearest-cell IDs, breaking ties by cell number."""
    if x.device.type != "cpu" or x.ndim != 2 or not x.is_floating_point() or not x.numel():
        raise ValueError("Expected a nonempty floating-point matrix on CPU")
    if not torch.isfinite(x).all():
        raise ValueError("Expected finite input vectors")
    if type(nlist) is not int or not 1 <= nlist <= len(x):
        raise ValueError("nlist must be between 1 and the number of vectors")
    if type(max_iter) is not int or max_iter <= 0:
        raise ValueError("max_iter must be a positive integer")

    def assign(centers):
        # Bound the temporary score matrix to 8192 x nlist.
        return torch.cat([centroid_scores(part, centers).argmax(1) for part in x.split(8192)])

    generator = torch.Generator(device="cpu").manual_seed(seed)
    centers = x[torch.randperm(len(x), generator=generator)[:nlist]]
    labels = assign(centers)
    for _ in range(max_iter):
        counts = torch.bincount(labels, minlength=nlist)
        centers = torch.zeros_like(centers).index_add_(0, labels, x)
        centers.div_(counts.clamp_min(1).unsqueeze(1))
        empty = counts == 0
        if empty.any():
            # Reuse the farthest points. Duplicate vectors can still leave empty cells.
            errors = (x - centers[labels]).square().sum(1)
            farthest = errors.argsort(descending=True, stable=True)[:int(empty.sum())]
            centers[empty] = x[farthest]
        updated = assign(centers)
        if torch.equal(labels, updated):
            break
        labels = updated
    return centers, labels
