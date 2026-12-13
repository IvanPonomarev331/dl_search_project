"""Export ranked runs separately from the shuffled, unjudged annotation pools."""

import io
import json
import random
from collections import Counter
from pathlib import Path

from src.data.dataset import UnixCorpusDataset
from src.data.prepare import file_sha256, write_json, write_jsonl


def _write_pool(directory, pool, seed, counts, query_count, *, protect=False):
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "pool.jsonl"
    content = io.StringIO()
    for row in pool:
        write_jsonl(content, {**row, "relevance": None})
    data = content.getvalue().encode("utf-8")
    if protect and path.exists() and path.read_bytes() != data:
        raise ValueError(
            "Existing annotation pool differs. Export your labels and back up "
            "artifacts/annotations before rebuilding the base pool without --rerank."
        )
    path.write_bytes(data)

    # Corpus text includes literal HTML and shell snippets. Never embed raw '<' in a script.
    payload = json.dumps(pool, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")
    template = Path(__file__).with_name("annotate.html").read_text(encoding="utf-8")
    if "rerank" in counts:
        template = template.replace("qrels.tsv", "qrels_rerank.tsv")
    page = template.replace("__POOL_ID__", file_sha256(path)).replace("__POOL_JSON__", payload)
    if not pool:
        page = '<!doctype html><meta charset="utf-8"><p>Новых пар для разметки нет.</p>'
    (directory / "annotate.html").write_text(page, encoding="utf-8")
    summary = {
        "queries": query_count, "top10_counts": counts, "unique_pairs": len(pool),
        "pairs_by_split": dict(Counter(row["split"] for row in pool)),
        "seed": seed, "pool_sha256": file_sha256(path),
    }
    write_json(directory / "summary.json", summary)
    return summary


def export_candidates(
    root: Path, corpus: Path, queries: list[dict], runs: list[dict], *, pool_seed: int | None
) -> dict:
    """Keep the original three-method pool and separately judge new reranker hits."""
    if not queries or len({q["_id"] for q in queries}) != len(queries):
        raise ValueError("Expected nonempty annotation queries with unique IDs")
    dataset = UnixCorpusDataset(corpus)
    positions = {dataset[i]["_id"]: i for i in range(len(dataset))}
    methods = ("bm25", "dense", "rrf") if pool_seed is not None else ("bm25",)
    rerank = pool_seed is not None and bool(runs) and "rerank" in runs[0]
    if rerank:
        methods += ("rerank",)
    by_method = {name: [] for name in methods}
    pool, extra = [], []
    rng = random.Random(pool_seed) if pool_seed is not None else None
    # Extra documents must not change the order or localStorage key of the base pool.
    extra_rng = random.Random(pool_seed) if rerank else None
    for query, rankings in zip(queries, runs, strict=True):
        if rankings.keys() != by_method.keys():
            raise ValueError(f"{query['_id']}: expected results from {methods}")
        candidates, additions = {}, {}
        for method in methods:
            top = rankings[method][:10]
            if rng is not None and len({doc for doc, _ in top}) != 10:
                raise ValueError(f"{query['_id']}: expected 10 distinct results from {method}")
            for rank, (doc_id, score) in enumerate(top, 1):
                doc = dataset[positions[doc_id]]
                row = {
                    "query_id": query["_id"], "split": query["split"], "query": query["text"],
                    "document_id": doc_id, "title": doc["title"], "text": doc["text"],
                    "url": doc["url"],
                }
                by_method[method].append({**row, "rank": rank, "score": score, "relevance": None})
                if method != "rerank":
                    candidates[doc_id] = row
                elif doc_id not in candidates:
                    additions[doc_id] = row
        # Starting with sorted IDs makes the shuffle independent of method order.
        for randomizer, rows, output in ((rng, candidates, pool), (extra_rng, additions, extra)):
            if randomizer is not None:
                ids = sorted(rows)
                randomizer.shuffle(ids)
                output.extend(rows[doc_id] for doc_id in ids)

    artifacts = root / "artifacts"
    counts = {name: len(rows) for name, rows in by_method.items()}
    if pool_seed is None:
        summary = counts
    else:
        base_counts = {k: v for k, v in counts.items() if k != "rerank"}
        summary = _write_pool(artifacts / "annotations", pool, pool_seed, base_counts,
                              len(queries), protect=rerank)
        if rerank:
            summary["rerank"] = _write_pool(artifacts / "rerank", extra, pool_seed,
                                            {"rerank": counts["rerank"]}, len(queries))
    for method, rows in by_method.items():
        path = artifacts / method / "annotation_candidates.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8", newline="\n") as out:
            for row in rows:
                write_jsonl(out, row)
    return summary
