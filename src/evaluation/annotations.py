"""Export ranked runs separately from the shuffled, unjudged annotation pool."""

import json
import random
from collections import Counter
from pathlib import Path

from src.data.dataset import UnixCorpusDataset
from src.data.prepare import file_sha256, write_json, write_jsonl


def export_candidates(
    root: Path, corpus: Path, queries: list[dict], runs: list[dict], *, pool_seed: int | None
) -> dict:
    """Without a pool seed, only produce the original standalone BM25 export."""
    if not queries or len({q["_id"] for q in queries}) != len(queries):
        raise ValueError("Expected nonempty annotation queries with unique IDs")
    dataset = UnixCorpusDataset(corpus)
    positions = {dataset[i]["_id"]: i for i in range(len(dataset))}
    methods = ("bm25", "dense", "rrf") if pool_seed is not None else ("bm25",)
    by_method = {name: [] for name in methods}
    pool = []
    rng = random.Random(pool_seed) if pool_seed is not None else None
    for query, rankings in zip(queries, runs, strict=True):
        if rankings.keys() != by_method.keys():
            raise ValueError(f"{query['_id']}: expected results from {methods}")
        candidates = {}
        for method, ranking in rankings.items():
            top = ranking[:10]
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
                candidates[doc_id] = row
        # Starting with sorted IDs makes the shuffle independent of method order.
        if rng is not None:
            ids = sorted(candidates)
            rng.shuffle(ids)
            pool.extend(candidates[doc_id] for doc_id in ids)

    counts = {}
    for method, rows in by_method.items():
        path = root / "artifacts" / method / "annotation_candidates.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8", newline="\n") as out:
            for row in rows:
                write_jsonl(out, row)
        counts[method] = len(rows)
    if pool_seed is None:
        return counts

    directory = root / "artifacts/annotations"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "pool.jsonl"
    with path.open("w", encoding="utf-8", newline="\n") as out:
        for row in pool:
            write_jsonl(out, {**row, "relevance": None})

    # Corpus text includes literal HTML and shell snippets. Never embed raw '<' in a script.
    payload = json.dumps(pool, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")
    template = Path(__file__).with_name("annotate.html").read_text(encoding="utf-8")
    page = template.replace("__POOL_ID__", file_sha256(path)).replace("__POOL_JSON__", payload)
    (directory / "annotate.html").write_text(page, encoding="utf-8")
    summary = {
        "queries": len(queries), "top10_counts": counts, "unique_pairs": len(pool),
        "pairs_by_split": dict(Counter(row["split"] for row in pool)),
        "seed": pool_seed, "pool_sha256": file_sha256(path),
    }
    write_json(directory / "summary.json", summary)
    return summary
