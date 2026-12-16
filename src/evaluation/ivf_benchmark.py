"""Measure IVF-Flat recall, work, latency and ranking quality against exact E5."""

import csv
import json
import platform
import statistics
import time
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

import torch

from src.data.prepare import file_sha256, prepare_corpus, write_json, write_jsonl
from src.retrieval.ivf import IVFIndex, ivf_index
from src.retrieval.pipeline import _corpus_path, _hybrid, _provenance, build_index
from src.retrieval.rrf import rrf
from src.retrieval.tokenizer import tokenize

from .ivf_plot import write_ivf_plot
from .metrics import ndcg_at_k


def recall_at_k(ranking, exact, k):
    """Lab 3 recall against exact nearest neighbors, independent of qrels."""
    expected = {doc for doc, _ in exact[:k]}
    found = {doc for doc, _ in ranking[:k]}
    return len(expected & found) / len(expected) if expected else 0.0


def _variants(root, dense, grid):
    yield dense
    for nlist in grid["nlist"]:
        index = ivf_index(root, dense, nlist=nlist, nprobe=1, build=True)
        for nprobe in grid["nprobe"]:
            yield replace(index, nprobe=nprobe)


def _search(index, vector, limit):
    if isinstance(index, IVFIndex):
        return index.search_with_stats(vector, limit)
    return index.search(vector, limit), len(index.doc_ids)


def _measure(indexes, vector, limit, start):
    """Rotate the first backend per query. Time only the CPU index lookup."""
    results = [None] * len(indexes)
    for step in range(len(indexes)):
        i = (start + step) % len(indexes)
        before = time.perf_counter_ns()
        hits, scanned = _search(indexes[i], vector, limit)
        elapsed = (time.perf_counter_ns() - before) / 1e6
        results[i] = hits, scanned, elapsed
    return results


def _summary(index, rows):
    ivf = isinstance(index, IVFIndex)
    base_bytes = (index.dense if ivf else index).embeddings.nbytes
    extra = index.extra_bytes if ivf else 0
    times = [r["ms"] for r in rows]
    scanned = statistics.fmean(r["scanned"] for r in rows)
    return {
        "backend": "ivf" if ivf else "exact",
        "nlist": index.nlist if ivf else 0, "nprobe": index.nprobe if ivf else 0,
        "recall@10": statistics.fmean(r["recall@10"] for r in rows),
        "recall@100": statistics.fmean(r["recall@100"] for r in rows),
        "mean_scanned": scanned, "scan_fraction": scanned / len(index.doc_ids),
        "mean_comparisons": scanned + (index.nlist if ivf else 0),
        "mean_ms": statistics.fmean(times), "median_ms": statistics.median(times),
        "p95_ms": sorted(times)[(95 * len(times) - 1) // 100],
        "extra_bytes": extra, "index_bytes": base_bytes + extra,
        **{f"{stage}_ndcg@10": statistics.fmean(r[f"{stage}_ndcg@10"] for r in rows)
           for stage in ("dense", "rrf", "rerank")},
    }


def _score_cascade(encoder, text, rows, judgments, baseline_scores=None):
    baseline = rows[0]["candidates"]
    other = {doc for row in rows[1:] for doc in row["candidates"]} - set(baseline)
    extra = sorted(other, key=lambda doc: (len(encoder.documents[doc]), doc))
    if baseline_scores is None:
        scores = dict(encoder.score_pairs(text, baseline))
    else:
        if set(baseline) != baseline_scores.keys():
            raise ValueError("Exact RRF candidates differ between the benchmark and IVF runs")
        scores = baseline_scores.copy()
    scores.update(encoder.score_pairs(text, extra))
    for row in rows:
        ranked = sorted(row.pop("candidates"), key=lambda doc: -scores[doc])
        row["rerank_ndcg@10"] = ndcg_at_k(ranked, judgments, 10)
    return len(scores)


def run_ivf_benchmark(root: Path) -> dict:
    """Rebuild from the corpus if needed. Never write to the annotation pools."""
    prepare_corpus(root / "configs/corpus.json", root / "data", root / "artifacts")
    index = build_index(root)
    hybrid = _hybrid(root, index, build=True, rerank=True)
    return compare_ivf(root, index, hybrid)


def compare_ivf(root: Path, index, hybrid, *, rerank_scores: dict | None = None) -> dict:
    """Share the exact run's MiniLM scores within one reproduction, never across runs."""
    config = json.loads((root / "configs/ivf.json").read_text(encoding="utf-8"))
    benchmark = _corpus_path(root).parent / "benchmark"
    with (benchmark / "queries.jsonl").open(encoding="utf-8") as source:
        queries = [json.loads(line) for line in source]
    if not queries:
        raise ValueError("Benchmark has no queries")
    judgments = defaultdict(dict)
    with (benchmark / "qrels.tsv").open(encoding="utf-8", newline="") as source:
        for row in csv.DictReader(source, delimiter="\t"):
            judgments[row["query-id"]][row["corpus-id"]] = int(row["score"])

    indexes = list(_variants(root, hybrid.dense, config["grid"]))
    limit = max(100, hybrid.depth)
    vectors = hybrid.encoder.encode([q["text"] for q in queries], is_query=True)
    for idx in indexes:
        for vector in vectors[:5]:
            _search(idx, vector, limit)
    print(f"Comparing {len(indexes)} indexes on {len(queries)} queries", flush=True)

    per_query = []
    for i, (query, vector) in enumerate(zip(queries, vectors, strict=True)):
        lexical = hybrid.bm25.search(tokenize(query["text"]), top_k=hybrid.depth)
        measured = _measure(indexes, vector, limit, i)
        exact = measured[0][0]
        rels = judgments[query["_id"]]
        rows = []
        for idx, (ranking, scanned, ms) in zip(indexes, measured):
            depth = hybrid.reranker.config["depth"]
            fused = rrf([lexical, ranking[:hybrid.depth]], k=hybrid.k, top_k=max(10, depth))
            rows.append({
                "query_id": query["_id"], "nlist": getattr(idx, "nlist", 0),
                "nprobe": getattr(idx, "nprobe", 0), "scanned": scanned, "ms": ms,
                "recall@10": recall_at_k(ranking, exact, 10),
                "recall@100": recall_at_k(ranking, exact, 100),
                "dense_ndcg@10": ndcg_at_k(ranking, rels, 10),
                "rrf_ndcg@10": ndcg_at_k(fused, rels, 10),
                "candidates": [doc for doc, _ in fused[:depth]],
            })
        per_query.append(rows)
        if (i + 1) % 200 == 0:
            print(f"Measured queries: {i + 1}", flush=True)

    pairs = 0
    for i, (query, rows) in enumerate(zip(queries, per_query), 1):
        known = rerank_scores[query["_id"]] if rerank_scores is not None else None
        pairs += _score_cascade(hybrid.reranker, query["text"], rows, judgments[query["_id"]], known)
        if i % 100 == 0:
            print(f"Reranked queries: {i}, distinct pairs: {pairs}", flush=True)

    table = [_summary(idx, [rows[i] for rows in per_query]) for i, idx in enumerate(indexes)]
    output = root / "artifacts/ivf"
    output.mkdir(parents=True, exist_ok=True)
    with (output / "benchmark.csv").open("w", encoding="utf-8", newline="") as dest:
        writer = csv.DictWriter(dest, fieldnames=table[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(table)
    write_ivf_plot(output)
    with (output / "per_query.jsonl").open("w", encoding="utf-8", newline="\n") as dest:
        for rows in per_query:
            for row in rows:
                write_jsonl(dest, row)
    summary = {
        "dataset": "cqadupstack-unix", "queries": len(queries), "documents": index.doc_count,
        "config": config, "measurements": table, "cross_encoder_pairs": pairs,
        "timing": {"device": "cpu", "torch_threads": torch.get_num_threads(),
                   "machine": platform.machine(), "torch": str(torch.__version__),
                   "top_k": limit, "warmup_queries": min(len(queries), 5)},
        "ivf_indexes": {str(v.nlist): v.metadata for v in indexes[1:]},
        "pipeline": _provenance(root, index, hybrid)["rerank"],
        "queries_sha256": file_sha256(benchmark / "queries.jsonl"),
        "qrels_sha256": file_sha256(benchmark / "qrels.tsv"),
        "benchmark_code_sha256": file_sha256(Path(__file__)),
        "metrics_code_sha256": file_sha256(Path(__file__).with_name("metrics.py")),
    }
    write_json(output / "benchmark.json", summary)
    return {"queries": len(queries), "variants": len(table), "results": "artifacts/ivf/benchmark.csv"}
