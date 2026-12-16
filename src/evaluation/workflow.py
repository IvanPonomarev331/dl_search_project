"""Reproduce the search project, keeping local and external judgments separate."""

import csv
import json
from pathlib import Path

from src.data.prepare import file_sha256, prepare_corpus, write_json
from src.retrieval.pipeline import (
    _corpus_path, _hybrid, _provenance, build_index, evaluate_benchmark, load_index,
)

from .annotations import export_candidates
from .experiments import METHODS, measure_runs, write_comparison
from .golden_set import coverage, read_qrels, read_queries
from .ivf_benchmark import compare_ivf


def _manual(root, index, hybrid, *, source: Path, output: Path, generate: bool):
    queries_path = source / "queries.jsonl"
    queries = read_queries(queries_path)
    paths = [source / name for name in ("qrels.tsv", "qrels_rerank.tsv")
             if (source / name).exists()]
    labels = read_qrels(paths, {q["_id"] for q in queries}, set(index.documents))
    seed = json.loads((root / "configs/corpus.json").read_text(encoding="utf-8"))["seed"]
    runs = hybrid.rankings([q["text"] for q in queries], top_k=None)
    rows = measure_runs(queries, runs, labels, require_grades=True)
    expected = set()
    top_tens = []
    for i, query in enumerate(queries):
        top = {}
        for method in METHODS:
            hits = rows[method][i]["top10"]
            if len({hit["document_id"] for hit in hits}) != 10:
                raise ValueError(f"{query['_id']}: expected 10 distinct results from {method}")
            top[method] = [(hit["document_id"], hit["score"]) for hit in hits]
            expected.update((query["_id"], doc) for doc, _ in top[method])
        top_tens.append(top)

    if generate and not all((root / "artifacts" / name / filename).is_file()
                            for name in ("annotations", "rerank")
                            for filename in ("pool.jsonl", "annotate.html")):
        export_candidates(root, _corpus_path(root), queries, top_tens, pool_seed=seed)

    status = coverage(queries, labels, expected)
    output.mkdir(parents=True, exist_ok=True)
    with (output / "missing.tsv").open("w", encoding="utf-8", newline="") as out:
        writer = csv.writer(out, delimiter="\t", lineterminator="\n")
        writer.writerow(["query-id", "corpus-id"])
        writer.writerows(status.pop("missing_pairs"))
    status["files"] = {p.name: file_sha256(p) for p in [queries_path, *paths]}
    status["queries"] = len(queries)
    write_json(output / "coverage.json", status)
    write_json(output / "pipeline.json", _provenance(root, index, hybrid)["rerank"])
    results = {}
    for split in ("dev", "test"):
        folder = output / split
        if not status["by_split"].get(split, {}).get("complete"):
            for name in ("results.csv", "ablations.csv", "per_query.jsonl", "errors.md",
                         "significance.json", "summary.json"):
                (folder / name).unlink(missing_ok=True)
            continue
        subset = {q["_id"] for q in queries if q["split"] == split}
        selected = {m: [r for r in rows[m] if r["query_id"] in subset] for m in METHODS}
        results[split] = write_comparison(folder, split, selected, labels, index.documents,
                                          seed=seed)
    return {"coverage": status, "evaluated_splits": list(results),
            **({"results": results} if results else {}),
            "output": str(output.relative_to(root))}


def evaluate_manual(root: Path, source: Path | None = None) -> dict:
    """Quick evaluation after a TSV export. Use existing indexes, skip the IVF grid."""
    index = load_index(root)
    hybrid = _hybrid(root, index, build=False, rerank=True)
    directory = "golden" if source is None else "custom"
    return _manual(root, index, hybrid, source=source or root / "data/annotations",
                   output=root / "artifacts/evaluation" / directory, generate=False)


def reproduce(root: Path) -> dict:
    """Rebuild the indexes as needed and run all four systems plus the IVF grid."""
    prepare_corpus(root / "configs/corpus.json", root / "data", root / "artifacts")
    index = build_index(root)
    hybrid = _hybrid(root, index, build=True, rerank=True)
    output = root / "artifacts/evaluation"
    print("Checking manual judgments", flush=True)
    manual = _manual(root, index, hybrid, source=root / "data/annotations",
                     output=output / "golden", generate=True)
    counts = manual["coverage"]
    print(f"Judged pairs: {counts['judged']}/{counts['expected']}. "
          f"Complete splits: {manual['evaluated_splits']}", flush=True)

    print("Evaluating the separate CQADupStack benchmark", flush=True)
    logits = {}
    summaries = evaluate_benchmark(root, index, hybrid, rerank_scores=logits)
    ivf = compare_ivf(root, index, hybrid, rerank_scores=logits)
    result = {
        "manual": manual,
        "benchmark": {name: data["metrics"] for name, data in summaries.items()},
        "ivf": ivf,
    }
    write_json(output / "reproduction.json", result)
    return result
