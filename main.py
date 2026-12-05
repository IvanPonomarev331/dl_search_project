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
    parser.parse_args()
    try:
        stats = prepare_corpus(
            PROJECT_ROOT / "configs/corpus.json",
            PROJECT_ROOT / "data",
            PROJECT_ROOT / "artifacts",
        )
    except (OSError, ValueError) as error:
        print(f"Data preparation failed: {error}", file=sys.stderr)
        return 1
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
