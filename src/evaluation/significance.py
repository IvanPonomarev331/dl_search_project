"""Two-sided paired randomization test for per-query nDCG@10."""

import math

import numpy as np


def paired_randomization(
    baseline: dict[str, float], run: dict[str, float], *, seed: int, samples: int = 100_000
) -> dict:
    """Test the mean of run minus baseline by swapping system labels within queries."""
    if not baseline or baseline.keys() != run.keys():
        raise ValueError("Both runs must have the same nonempty set of query IDs")
    if any(not isinstance(q, str) or not q.strip() for q in baseline):
        raise ValueError("Expected nonempty string query IDs")
    if type(seed) is not int or seed < 0 or type(samples) is not int or samples < 1:
        raise ValueError("Expected a nonnegative integer seed and a positive sample count")

    scores = np.array([(baseline[q], run[q]) for q in sorted(baseline)], dtype=float)
    if not np.isfinite(scores).all():
        raise ValueError("Expected finite per-query scores")
    delta = scores[:, 1] - scores[:, 0]
    delta = delta[delta != 0]
    total = math.fsum(delta)
    n = len(delta)
    tolerance = 32 * np.finfo(float).eps * np.abs(delta).sum()
    threshold = abs(total) - tolerance

    if n <= 20:
        mode = "exact"
        sums = np.zeros(1)
        for value in delta:
            sums = np.concatenate((sums + value, sums - value))
        permutations = len(sums)
        p_value = np.count_nonzero(np.abs(sums) >= threshold) / permutations
    else:
        mode = "monte_carlo"
        rng = np.random.default_rng(seed)
        permutations = samples
        batch = max(1, 262_144 // n)
        hits = 0
        for start in range(0, samples, batch):
            size = min(batch, samples - start)
            signs = 2 * rng.integers(0, 2, (size, n), dtype=np.int8) - 1
            sums = (signs * delta).sum(axis=1)
            hits += np.count_nonzero(np.abs(sums) >= threshold)
        p_value = (hits + 1) / (samples + 1)

    return {
        "p_value": float(p_value),
        "mean_delta": total / len(baseline),
        "queries": len(baseline),
        "nonzero_pairs": n,
        "mode": mode,
        "permutations": permutations,
        "seed": seed,
    }
