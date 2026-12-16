"""Batch raw texts for indexing and, later, model tokenization."""

import torch
from torch.utils.data import DataLoader

from .dataset import UnixCorpusDataset


def create_corpus_loader(
    dataset: UnixCorpusDataset,
    batch_size: int = 32,
    shuffle: bool = False,
    seed: int = 20260605,
    num_workers: int = 0,
) -> DataLoader[dict[str, str]]:
    """Return batches of string lists; shuffled order uses an isolated seed."""
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        generator=generator,
        num_workers=num_workers,
    )
