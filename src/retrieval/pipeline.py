"""Build, search, and evaluate the reproducible BM25 baseline."""

import csv
import json
from collections import defaultdict
from pathlib import Path

from src.data.dataset import UnixCorpusDataset
from src.data.loader import create_corpus_loader
from src.data.prepare import file_sha256, prepare_corpus, write_json, write_jsonl
from src.evaluation.metrics import evaluate_ranking

from .bm25 import BM25
from .index import InvertedIndex
from .tokenizer import TOKENIZER_VERSION, tokenize


DATASET = "cqadupstack-unix"


def _corpus_path(root: Path) -> Path:
    path = root / "data/processed" / DATASET / "corpus.jsonl"
    if not path.exists():
        raise ValueError("Prepared corpus is missing. Run: python main.py prepare-data")
    return path


def _config(root: Path) -> dict:
    config = json.loads((root / "configs/bm25.json").read_text(encoding="utf-8"))
    if config.get("tokenizer") != TOKENIZER_VERSION:
        raise ValueError(f"Expected tokenizer version {TOKENIZER_VERSION}")
    return config


def _index_metadata(root: Path) -> dict:
    return {
        "corpus_sha256": file_sha256(_corpus_path(root)),
        "text_fields": ["title", "text"],
        "tokenizer": TOKENIZER_VERSION,
        "tokenizer_sha256": file_sha256(Path(__file__).with_name("tokenizer.py")),
        "index_builder_sha256": file_sha256(Path(__file__).with_name("index.py")),
        "dataset_code_sha256": file_sha256(Path(__file__).parents[1] / "data/dataset.py"),
    }


def build_index(root: Path) -> InvertedIndex:
    _config(root)
    metadata = _index_metadata(root)
    dataset = UnixCorpusDataset(_corpus_path(root))
    loader = create_corpus_loader(dataset, batch_size=128)

    def documents():
        for batch in loader:
            for position in range(len(batch["_id"])):
                yield {field: batch[field][position]
                       for field in ("_id", "title", "url", "search_text")}

    index = InvertedIndex.build(documents(), tokenize)
    index.save(root / "artifacts/index/bm25.json", metadata)
    return index


def load_index(root: Path) -> InvertedIndex:
    _config(root)
    path = root / "artifacts/index/bm25.json"
    if not path.exists():
        raise ValueError("BM25 index is missing. Run: python main.py build-index")
    index = InvertedIndex.load(path)
    if index.metadata != _index_metadata(root):
        raise ValueError("Corpus/tokenizer/index code changed. Run: python main.py build-index")
    return index


def _retriever(root: Path, index: InvertedIndex) -> BM25:
    config = _config(root)
    return BM25(index, k1=config["k1"], b=config["b"])


def search(root: Path, query: str, top_k: int = 10) -> dict:
    index = load_index(root)
    tokens = tokenize(query)
    ranking = _retriever(root, index).search(tokens, top_k=top_k)
    return {
        "query": query,
        "tokens": tokens,
        "results": [
            {"rank": rank, "document_id": doc_id, "score": score, **index.documents[doc_id]}
            for rank, (doc_id, score) in enumerate(ranking, start=1)
        ],
    }


def evaluate_benchmark(root: Path, index: InvertedIndex) -> dict:
    benchmark = _corpus_path(root).parent / "benchmark"
    relevance = defaultdict(dict)
    with (benchmark / "qrels.tsv").open(encoding="utf-8", newline="") as source:
        for row in csv.DictReader(source, delimiter="\t"):
            relevance[row["query-id"]][row["corpus-id"]] = int(row["score"])
    output = root / "artifacts/bm25"
    output.mkdir(parents=True, exist_ok=True)
    retriever = _retriever(root, index)
    totals = {"nDCG@10": 0.0, "AP": 0.0, "RR": 0.0}
    count = 0
    with (benchmark / "queries.jsonl").open(encoding="utf-8") as queries:
        with (output / "benchmark_per_query.jsonl").open(
            "w", encoding="utf-8", newline="\n"
        ) as out:
            for line in queries:
                query = json.loads(line)
                # AP and RR use the full ranking, not just the saved top ten.
                ranking = retriever.search(tokenize(query["text"]), top_k=None)
                scores = evaluate_ranking(ranking, relevance[query["_id"]])
                for name, value in scores.items():
                    totals[name] += value
                count += 1
                write_jsonl(out, {
                    "query_id": query["_id"], "query": query["text"], **scores,
                    "top10": [{"document_id": doc_id, "score": score}
                              for doc_id, score in ranking[:10]],
                })
                if count % 200 == 0:
                    print(f"Evaluated benchmark queries: {count}", flush=True)
    if not count:
        raise ValueError("Benchmark has no queries")
    summary = {
        "dataset": DATASET,
        "evaluation_set": "original_duplicate_question_benchmark",
        "queries": count,
        "documents": index.doc_count,
        "config": _config(root),
        "index_metadata": index.metadata,
        "queries_sha256": file_sha256(benchmark / "queries.jsonl"),
        "qrels_sha256": file_sha256(benchmark / "qrels.tsv"),
        "bm25_code_sha256": file_sha256(Path(__file__).with_name("bm25.py")),
        "metrics_code_sha256": file_sha256(
            Path(__file__).parents[1] / "evaluation/metrics.py"
        ),
        "metrics": {
            "nDCG@10": totals["nDCG@10"] / count,
            "MAP": totals["AP"] / count,
            "MRR": totals["RR"] / count,
        },
        "unjudged_documents": "treated_as_nonrelevant_for_benchmark_metrics",
        "ranking_scope": "all_documents_with_positive_bm25_score",
    }
    write_json(output / "benchmark_metrics.json", summary)
    return summary


def export_annotation_candidates(root: Path, index: InvertedIndex) -> int:
    queries_path = root / "data/annotations/queries.jsonl"
    if not queries_path.exists():
        return 0
    dataset = UnixCorpusDataset(_corpus_path(root))
    positions = {dataset[i]["_id"]: i for i in range(len(dataset))}
    output = root / "artifacts/bm25"
    output.mkdir(parents=True, exist_ok=True)
    count = 0
    retriever = _retriever(root, index)
    with queries_path.open(encoding="utf-8") as queries:
        with (output / "annotation_candidates.jsonl").open(
            "w", encoding="utf-8", newline="\n"
        ) as out:
            for line in queries:
                query = json.loads(line)
                ranking = retriever.search(tokenize(query["text"]), top_k=10)
                for rank, (doc_id, score) in enumerate(ranking, start=1):
                    document = dataset[positions[doc_id]]
                    write_jsonl(out, {
                        "query_id": query["_id"], "split": query["split"],
                        "query": query["text"], "document_id": doc_id,
                        "title": document["title"], "text": document["text"],
                        "url": document["url"], "rank": rank, "score": score,
                        "relevance": None,
                    })
                    count += 1
    return count


def run_baseline(root: Path) -> dict:
    prepare_corpus(root / "configs/corpus.json", root / "data", root / "artifacts")
    print("Building BM25 index", flush=True)
    index = build_index(root)
    summary = evaluate_benchmark(root, index)
    count = export_annotation_candidates(root, index)
    print(f"Exported unjudged annotation candidates: {count}", flush=True)
    return summary
