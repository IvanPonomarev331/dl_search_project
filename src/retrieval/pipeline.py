"""Build, search and evaluate BM25, E5, RRF and an optional cross-encoder."""

import csv
import json
from collections import defaultdict
from pathlib import Path

from src.data.dataset import UnixCorpusDataset
from src.data.loader import create_corpus_loader
from src.data.prepare import file_sha256, prepare_corpus, write_json, write_jsonl
from src.evaluation.annotations import export_candidates
from src.evaluation.metrics import evaluate_ranking

from .bm25 import BM25
from .dense import DenseIndex, E5Encoder, dense_index
from .hybrid import Hybrid
from .index import InvertedIndex
from .ivf import ivf_index
from .rerank import CrossEncoder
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


def build_dense(root: Path) -> DenseIndex:
    corpus = _corpus_path(root)
    return dense_index(root, corpus, E5Encoder(root), build=True)


def _hybrid(root: Path, index: InvertedIndex, *, build: bool, rerank: bool = False) -> Hybrid:
    config = json.loads((root / "configs/rrf.json").read_text(encoding="utf-8"))
    corpus = _corpus_path(root)
    encoder = E5Encoder(root)
    dense = dense_index(root, corpus, encoder, build=build)
    reranker = CrossEncoder(root, corpus, encoder.device) if rerank else None
    return Hybrid(_retriever(root, index), encoder, dense, reranker=reranker, **config)


def search(root: Path, query: str, top_k: int = 10, method: str = "bm25", *,
           ivf: bool = False, nlist: int | None = None, nprobe: int | None = None) -> dict:
    if not ivf and (nlist is not None or nprobe is not None):
        raise ValueError("--nlist and --nprobe require --ivf")
    if ivf and method == "bm25":
        raise ValueError("IVF requires --method dense, rrf or rerank")
    result = {"query": query, "method": method}

    def backend(dense):
        if not ivf:
            return dense
        index = ivf_index(root, dense, nlist=nlist, nprobe=nprobe, build=False)
        result["ivf"] = {"nlist": index.nlist, "nprobe": index.nprobe}
        return index

    if method == "dense":
        corpus = _corpus_path(root)
        encoder = E5Encoder(root)
        dense = backend(dense_index(root, corpus, encoder, build=False))
        vector = encoder.encode([query], is_query=True)[0]
        ranking = dense.search(vector, top_k)
        # Standalone dense search does not need the lexical index.
        ids = {doc_id for doc_id, _ in ranking}
        documents = {
            doc["_id"]: {"title": doc["title"], "url": doc["url"]}
            for doc in UnixCorpusDataset(corpus) if doc["_id"] in ids
        }
    elif method in ("bm25", "rrf", "rerank"):
        index = load_index(root)
        documents = index.documents
        if method == "bm25":
            result["tokens"] = tokenize(query)
            ranking = _retriever(root, index).search(result["tokens"], top_k=top_k)
        else:
            hybrid = _hybrid(root, index, build=False, rerank=method == "rerank")
            hybrid.dense = backend(hybrid.dense)
            ranking = next(hybrid.rankings([query], top_k))[method]
    else:
        raise ValueError(f"Unknown method: {method}")
    result["results"] = [
        {"rank": rank, "document_id": doc_id, "score": score, **documents[doc_id]}
        for rank, (doc_id, score) in enumerate(ranking, start=1)
    ]
    return result


def _rankings(root, index, queries, hybrid, top_k):
    if not queries:
        raise ValueError("Expected at least one query")
    texts = [q["text"] for q in queries]
    if hybrid is not None:
        return hybrid.rankings(texts, top_k=top_k)
    bm25 = _retriever(root, index)
    return ({"bm25": bm25.search(tokenize(text), top_k=top_k)} for text in texts)


def _provenance(root: Path, index: InvertedIndex, hybrid: Hybrid | None):
    lexical = {
        "config": _config(root), "index_metadata": index.metadata,
        "bm25_code_sha256": file_sha256(Path(__file__).with_name("bm25.py")),
        "ranking_scope": "all_documents_with_positive_bm25_score",
    }
    methods = {"bm25": lexical}
    if hybrid is not None:
        methods["dense"] = {
            "index_metadata": hybrid.dense.metadata, "query_device": hybrid.encoder.device,
            "ranking_scope": "all_documents_by_cosine_similarity",
        }
        methods["rrf"] = {
            "config": {"k": hybrid.k, "depth": hybrid.depth},
            "rrf_code_sha256": file_sha256(Path(__file__).with_name("rrf.py")),
            "hybrid_code_sha256": file_sha256(Path(__file__).with_name("hybrid.py")),
            "ranking_scope": "union_of_top_depth_from_each_method",
            "inputs": {"bm25": lexical, "dense": methods["dense"]},
        }
        if hybrid.reranker is not None:
            methods["rerank"] = {
                "config": hybrid.reranker.config,
                "device": hybrid.reranker.device,
                "rerank_code_sha256": file_sha256(Path(__file__).with_name("rerank.py")),
                "ranking_scope": "top_depth_rrf_candidates_by_cross_encoder_logit",
                "inputs": {"rrf": methods["rrf"]},
            }
    return methods


def evaluate_benchmark(root: Path, index: InvertedIndex, hybrid: Hybrid | None = None) -> dict:
    benchmark = _corpus_path(root).parent / "benchmark"
    relevance = defaultdict(dict)
    with (benchmark / "qrels.tsv").open(encoding="utf-8", newline="") as source:
        for row in csv.DictReader(source, delimiter="\t"):
            relevance[row["query-id"]][row["corpus-id"]] = int(row["score"])
    with (benchmark / "queries.jsonl").open(encoding="utf-8") as source:
        queries = [json.loads(line) for line in source]
    if not queries:
        raise ValueError("Benchmark has no queries")

    # Keep only the top ten and per-query metrics, not all 47k scores per query.
    rows = defaultdict(list)
    runs = _rankings(root, index, queries, hybrid, top_k=None)
    for count, (query, rankings) in enumerate(zip(queries, runs, strict=True), 1):
        for method, ranking in rankings.items():
            scores = evaluate_ranking(ranking, relevance[query["_id"]])
            rows[method].append({
                "query_id": query["_id"], "query": query["text"], **scores,
                "top10": [{"document_id": doc_id, "score": score}
                          for doc_id, score in ranking[:10]],
            })
        if count % 200 == 0:
            print(f"Evaluated benchmark queries: {count}", flush=True)

    summaries = {}
    for method, provenance in _provenance(root, index, hybrid).items():
        output = root / "artifacts" / method
        output.mkdir(parents=True, exist_ok=True)
        totals = {"nDCG@10": 0.0, "AP": 0.0, "RR": 0.0}
        with (output / "benchmark_per_query.jsonl").open(
            "w", encoding="utf-8", newline="\n"
        ) as out:
            for row in rows[method]:
                write_jsonl(out, row)
                for field in totals:
                    totals[field] += row[field]
        summary = {
            "dataset": DATASET, "evaluation_set": "original_duplicate_question_benchmark",
            "queries": len(queries), "documents": index.doc_count, **provenance,
            "queries_sha256": file_sha256(benchmark / "queries.jsonl"),
            "qrels_sha256": file_sha256(benchmark / "qrels.tsv"),
            "metrics_code_sha256": file_sha256(
                Path(__file__).parents[1] / "evaluation/metrics.py"
            ),
            "metrics": {
                name: totals[field] / len(queries)
                for name, field in (("nDCG@10", "nDCG@10"), ("MAP", "AP"), ("MRR", "RR"))
            },
            "unjudged_documents": "treated_as_nonrelevant_for_benchmark_metrics",
        }
        write_json(output / "benchmark_metrics.json", summary)
        summaries[method] = summary
    return summaries if hybrid else summaries["bm25"]


def _annotations(root: Path, index: InvertedIndex, hybrid: Hybrid | None) -> dict:
    queries_path = root / "data/annotations/queries.jsonl"
    with queries_path.open(encoding="utf-8") as source:
        queries = [json.loads(line) for line in source]
    seed = None
    if hybrid:
        seed = json.loads((root / "configs/corpus.json").read_text(encoding="utf-8"))["seed"]
    runs = list(_rankings(root, index, queries, hybrid, top_k=10))
    return export_candidates(root, _corpus_path(root), queries, runs, pool_seed=seed)


def export_annotation_candidates(root: Path, index: InvertedIndex) -> int:
    if not (root / "data/annotations/queries.jsonl").exists():
        return 0
    return _annotations(root, index, None)["bm25"]


def run_baseline(root: Path) -> dict:
    prepare_corpus(root / "configs/corpus.json", root / "data", root / "artifacts")
    print("Building BM25 index", flush=True)
    index = build_index(root)
    summary = evaluate_benchmark(root, index)
    count = export_annotation_candidates(root, index)
    print(f"Exported unjudged annotation candidates: {count}", flush=True)
    return summary


def run_retrieval(root: Path, *, benchmark: bool = True, rerank: bool = False) -> dict:
    prepare_corpus(root / "configs/corpus.json", root / "data", root / "artifacts")
    print("Building BM25 index", flush=True)
    index = build_index(root)
    print("Loading E5 and checking dense index", flush=True)
    hybrid = _hybrid(root, index, build=True, rerank=rerank)
    result = {"annotations": _annotations(root, index, hybrid)}
    print("Saved artifacts/annotations/annotate.html", flush=True)
    if rerank:
        print("Saved additional candidates in artifacts/rerank/annotate.html", flush=True)
    if benchmark:
        summaries = evaluate_benchmark(root, index, hybrid)
        result["benchmark"] = {name: data["metrics"] for name, data in summaries.items()}
    return result
