"""Reproducible project commands. Run from any working directory."""

import argparse
import json
import sys
from pathlib import Path

from src.data.prepare import prepare_corpus


PROJECT_ROOT = Path(__file__).resolve().parent


def main() -> int:
    parser = argparse.ArgumentParser(description="Unix problem search")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser(
        "prepare-data", help="Download, validate, and prepare the pinned Unix corpus"
    )
    commands.add_parser("build-index", help="Build and save the hand-written BM25 index")
    search_parser = commands.add_parser("search", help="Search prepared Unix questions")
    search_parser.add_argument("query")
    search_parser.add_argument("--top-k", type=int, default=10)
    commands.add_parser(
        "bm25-baseline", help="Prepare data, build index, evaluate, export annotation candidates"
    )
    args = parser.parse_args()
    try:
        if args.command == "prepare-data":
            result = prepare_corpus(
                PROJECT_ROOT / "configs/corpus.json",
                PROJECT_ROOT / "data",
                PROJECT_ROOT / "artifacts",
            )
        else:
            from src.retrieval.pipeline import build_index, run_baseline, search

            if args.command == "build-index":
                index = build_index(PROJECT_ROOT)
                result = {
                    "documents": index.doc_count,
                    "vocabulary": len(index.postings),
                    "average_document_tokens": index.avg_doc_length,
                    "index": "artifacts/index/bm25.json",
                }
            elif args.command == "search":
                result = search(PROJECT_ROOT, args.query, top_k=args.top_k)
            else:
                result = run_baseline(PROJECT_ROOT)
    except (OSError, ValueError) as error:
        print(f"Command failed: {error}", file=sys.stderr)
        return 1
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
