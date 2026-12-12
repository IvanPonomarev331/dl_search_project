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
    commands.add_parser("build-index", help="Build and save the BM25 inverted index")
    search_parser = commands.add_parser("search", help="Search the saved BM25 index")
    search_parser.add_argument("query", help="Free-text query")
    search_parser.add_argument("--limit", type=int, default=10, help="Maximum results")
    args = parser.parse_args()
    if args.command == "search" and args.limit < 1:
        search_parser.error("--limit must be at least 1")

    config_path = PROJECT_ROOT / "configs/corpus.json"
    data_dir = PROJECT_ROOT / "data"
    artifacts_dir = PROJECT_ROOT / "artifacts"
    try:
        if args.command == "prepare-data":
            stats = prepare_corpus(config_path, data_dir, artifacts_dir)
            print(json.dumps(stats, ensure_ascii=False, indent=2))
            return 0
        dataset = json.loads(config_path.read_text(encoding="utf-8"))["dataset"]
        index_path = artifacts_dir / "indexes" / dataset / "bm25.json.gz"
        if args.command == "build-index":
            build_index(data_dir / "processed" / dataset / "corpus.jsonl", index_path)
        else:
            print_results(index_path, args.query, args.limit)
    except (OSError, ValueError) as error:
        operation = "Data preparation" if args.command == "prepare-data" else args.command
        print(f"{operation} failed: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
