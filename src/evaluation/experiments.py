"""One scoring protocol for the duplicate benchmark and the graded manual splits."""

import csv
from collections import defaultdict
from pathlib import Path

from src.data.prepare import write_json, write_jsonl

from .errors import write_errors
from .metrics import evaluate_ranking
from .significance import paired_randomization


METHODS = ("bm25", "dense", "rrf", "rerank")
METRICS = {"nDCG@10": "nDCG@10", "MAP": "AP", "MRR": "RR"}


def measure_runs(queries, runs, relevance, *, rerank_scores=None, require_grades=False):
    """Score full rankings while retaining just top tens and positions of known positives."""
    rows = defaultdict(list)
    for count, (query, rankings) in enumerate(zip(queries, runs, strict=True), 1):
        qid = query["_id"]
        rels = relevance.get(qid, {})
        complete = not require_grades or all(
            doc in rels for ranking in rankings.values() for doc, _ in ranking[:10]
        )
        for method, ranking in rankings.items():
            metrics = evaluate_ranking(ranking, rels) if complete else {}
            rows[method].append({
                "query_id": qid, "query": query["text"], **metrics,
                "top10": [{"document_id": doc, "score": score} for doc, score in ranking[:10]],
                "positive_ranks": {doc: rank for rank, (doc, _) in enumerate(ranking, 1)
                                   if rels.get(doc, 0) > 0},
            })
        if rerank_scores is not None:
            rerank_scores[qid] = dict(rankings["rerank"])
        if count % 200 == 0:
            print(f"Evaluated queries: {count}", flush=True)
    return dict(rows)


def averages(rows):
    totals = dict.fromkeys(METRICS, 0.0)
    for row in rows:
        for name, field in METRICS.items():
            totals[name] += row[field]
    return {key: value / len(rows) for key, value in totals.items()}


def _csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def write_comparison(directory: Path, split: str, rows: dict, relevance: dict,
                     documents: dict, *, seed: int) -> dict:
    """Compare only aligned queries. The test contrast is fixed before scoring."""
    directory.mkdir(parents=True, exist_ok=True)
    ids = [row["query_id"] for row in rows["bm25"]]
    if not ids or len(ids) != len(set(ids)) or any(
        [row["query_id"] for row in rows[method]] != ids for method in METHODS
    ):
        raise ValueError("Expected identical ordered query IDs for all methods")

    metrics = {m: averages(rows[m]) for m in METHODS}
    table = [{"method": m, "queries": len(ids), **metrics[m]} for m in METHODS]
    _csv(directory / "results.csv", table)
    effects = []
    for component, without, with_it in (("BM25 in RRF", "dense", "rrf"),
                                        ("MiniLM", "rrf", "rerank")):
        effects.append({
            "component": component, "without": without, "with": with_it,
            **{name: metrics[with_it][name] - metrics[without][name] for name in METRICS},
        })
    _csv(directory / "ablations.csv", effects)
    with (directory / "per_query.jsonl").open("w", encoding="utf-8", newline="\n") as out:
        for i, qid in enumerate(ids):
            for method in METHODS:
                row = rows[method][i]
                hits = [{**hit, "grade": relevance[qid].get(hit["document_id"])}
                        for hit in row["top10"]]
                write_jsonl(out, {"method": method, **row, "top10": hits})

    report = {"split": split, "queries": len(ids), "metrics": metrics, "ablations": effects,
              "no_known_positive": [qid for qid in ids if not any(relevance[qid].values())]}
    if split in ("test", "benchmark"):
        def scores(method):
            return {r["query_id"]: r["nDCG@10"] for r in rows[method]}

        test = {
            "metric": "nDCG@10", "baseline": "bm25", "run": "rerank",
            "alternative": "two-sided", "alpha": 0.05,
            **paired_randomization(scores("bm25"), scores("rerank"), seed=seed),
        }
        report["significance"] = test
        write_json(directory / "significance.json", test)
    write_errors(directory, rows, relevance, documents)
    write_json(directory / "summary.json", report)
    return report
