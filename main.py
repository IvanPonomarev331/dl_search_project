"""Reproducible project commands. Run from any working directory."""

import argparse
import json
import sys
from pathlib import Path

from src.data.prepare import prepare_corpus
from src.search.bm25 import BM25Index


PROJECT_ROOT = Path(__file__).resolve().parent


def build_index(corpus_path: Path, index_path: Path) -> None:
    if not corpus_path.is_file():
        raise ValueError(f"Corpus not found at {corpus_path}. Run prepare-data first.")

    from src.data.dataset import UnixCorpusDataset

    index = BM25Index.build(UnixCorpusDataset(corpus_path))
    index.save(index_path)
    print(
        f"Indexed {len(index.documents):,} documents and {len(index.postings):,} terms."
        f" Saved to {index_path}"
    )


def print_results(index_path: Path, query: str, limit: int) -> None:
    if not index_path.is_file():
        raise ValueError(f"BM25 index not found at {index_path}. Run build-index first.")
    index = BM25Index.load(index_path)
    results = index.search(query, limit)
    if not results:
        print("No matching documents.")
        return
    for rank, (doc_id, score) in enumerate(results, start=1):
        document = index.documents[doc_id]
        print(f"{rank}. {document['title']}  [id={doc_id}, score={score:.6f}]")
        print(f"   {document['url']}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Unix problem search")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser(
        "prepare-data", help="Download, validate, and prepare the pinned Unix corpus"
    )
    commands.add_parser("build-index", help="Build and save the hand-written BM25 index")
    commands.add_parser("build-dense", help="Build or reuse the E5 document embeddings")
    ivf_build = commands.add_parser("build-ivf", help="Build or reuse IVF on E5 embeddings")
    ivf_build.add_argument("--nlist", type=int, help="Number of IVF cells")
    commands.add_parser("ivf-benchmark", help="Compare IVF configurations with exact search")
    search_parser = commands.add_parser("search", help="Search prepared Unix questions")
    search_parser.add_argument("query")
    search_parser.add_argument("--top-k", type=int, default=10)
    search_parser.add_argument("--method", choices=("bm25", "dense", "rrf", "rerank"),
                               default="bm25")
    search_parser.add_argument("--ivf", action="store_true", help="Use IVF for the dense stage")
    search_parser.add_argument("--nlist", type=int, help="Number of IVF cells in the index")
    search_parser.add_argument("--nprobe", type=int, help="Number of IVF cells to search")
    commands.add_parser(
        "bm25-baseline", help="Prepare data, build index, evaluate, export annotation candidates"
    )
    retrieval = commands.add_parser(
        "retrieval", help="Run BM25, E5 and RRF and export a pooled annotation file"
    )
    retrieval.add_argument("--skip-benchmark", action="store_true",
                           help="Only generate the runs and pool for the local queries")
    retrieval.add_argument("--rerank", action="store_true",
                           help="Also rerank RRF candidates using the MiniLM cross-encoder")
    args = parser.parse_args()
    try:
        if args.command == "prepare-data":
            result = prepare_corpus(
                PROJECT_ROOT / "configs/corpus.json",
                PROJECT_ROOT / "data",
                PROJECT_ROOT / "artifacts",
            )
        else:
            from src.retrieval.pipeline import (
                build_dense, build_index, run_baseline, run_retrieval, search,
            )

            if args.command == "build-index":
                index = build_index(PROJECT_ROOT)
                result = {
                    "documents": index.doc_count,
                    "vocabulary": len(index.postings),
                    "average_document_tokens": index.avg_doc_length,
                    "index": "artifacts/index/bm25.json",
                }
            elif args.command == "build-dense":
                index = build_dense(PROJECT_ROOT)
                result = {
                    "documents": len(index.doc_ids),
                    "dimensions": index.embeddings.shape[1],
                    "index": "artifacts/index/dense.pt",
                }
            elif args.command == "build-ivf":
                from src.retrieval.ivf import ivf_index

                index = ivf_index(PROJECT_ROOT, build_dense(PROJECT_ROOT), build=True,
                                  nlist=args.nlist, nprobe=1)
                result = {
                    "documents": len(index.doc_ids), "nlist": index.nlist,
                    "extra_bytes": index.extra_bytes,
                    "index": f"artifacts/index/ivf_{index.nlist}.pt",
                }
            elif args.command == "ivf-benchmark":
                from src.evaluation.ivf_benchmark import run_ivf_benchmark

                result = run_ivf_benchmark(PROJECT_ROOT)
            elif args.command == "search":
                result = search(PROJECT_ROOT, args.query, top_k=args.top_k, method=args.method,
                                ivf=args.ivf, nlist=args.nlist, nprobe=args.nprobe)
            elif args.command == "retrieval":
                result = run_retrieval(PROJECT_ROOT, benchmark=not args.skip_benchmark,
                                       rerank=args.rerank)
            else:
                result = run_baseline(PROJECT_ROOT)
    except (OSError, ValueError) as error:
        print(f"Command failed: {error}", file=sys.stderr)
        return 1
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
