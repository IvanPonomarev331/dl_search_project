"""Download a pinned corpus snapshot and prepare validated JSONL files."""

import csv
import hashlib
import json
import math
import os
import statistics
import tempfile
from pathlib import Path
from urllib.request import Request, urlopen


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def download_file(url: str, destination: Path, expected_sha256: str) -> None:
    """Reuse a verified cache; never accept an incomplete or changed download."""
    if destination.exists():
        if file_sha256(destination) != expected_sha256:
            raise ValueError(
                f"SHA256 mismatch: {destination}. Remove this cached file and retry."
            )
        return

    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = None
    try:
        request = Request(url, headers={"User-Agent": "dl-search-project/0.1"})
        with urlopen(request, timeout=60) as response:
            with tempfile.NamedTemporaryFile(dir=destination.parent, delete=False) as out:
                temporary_path = Path(out.name)
                for block in iter(lambda: response.read(1024 * 1024), b""):
                    out.write(block)
        if file_sha256(temporary_path) != expected_sha256:
            raise ValueError(f"SHA256 mismatch for downloaded file: {url}")
        os.replace(temporary_path, destination)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def read_records(path: Path, *, with_title: bool):
    """Read records without changing whitespace, case, code, or document IDs."""
    seen = set()
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            location = f"{path}:{line_number}"
            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"{location}: invalid JSON") from error
            fields = ("_id", "title", "text") if with_title else ("_id", "text")
            if not isinstance(row, dict) or any(
                not isinstance(row.get(field), str) for field in fields
            ):
                raise ValueError(f"{location}: expected string fields {fields}")
            identifier = row["_id"]
            if not identifier.isascii() or not identifier.isdigit():
                raise ValueError(f"{location}: expected a numeric Stack Exchange ID")
            if identifier in seen:
                raise ValueError(f"{location}: duplicate ID {identifier}")
            content = row["title"] + row["text"] if with_title else row["text"]
            if not content.strip():
                raise ValueError(f"{location}: empty document/query {identifier}")
            seen.add(identifier)
            yield {field: row[field] for field in fields}


def write_json(path: Path, value: dict) -> None:
    path.write_text(
        json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )


def write_jsonl(stream, row: dict) -> None:
    stream.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")


def prepare_corpus(config_path: Path, data_dir: Path, artifacts_dir: Path) -> dict:
    config = json.loads(config_path.read_text(encoding="utf-8"))
    name = config["dataset"]
    raw_dir = data_dir / "raw" / name
    output_dir = data_dir / "processed" / name
    report_dir = artifacts_dir / "data"
    for filename, source in config["source"]["files"].items():
        print(f"Checking source: {filename}", flush=True)
        download_file(source["url"], raw_dir / filename, source["sha256"])

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output_dir.parent) as temporary_dir:
        stage = Path(temporary_dir)
        (stage / "benchmark").mkdir()
        document_ids = set()
        query_ids = set()
        lengths = []
        body_hashes = set()
        document_hashes = set()
        empty_titles = empty_bodies = 0
        with (stage / "corpus.jsonl").open("w", encoding="utf-8", newline="\n") as out:
            for row in read_records(raw_dir / "corpus.jsonl", with_title=True):
                document_ids.add(row["_id"])
                lengths.append(len(row["text"].split()))
                empty_titles += not row["title"].strip()
                empty_bodies += not row["text"].strip()
                body_digest = hashlib.sha256(row["text"].encode()).hexdigest()
                body_hashes.add(body_digest)
                document_hashes.add((row["title"], body_digest))
                row["url"] = f"https://unix.stackexchange.com/questions/{row['_id']}"
                write_jsonl(out, row)

        with (stage / "benchmark/queries.jsonl").open("w", encoding="utf-8", newline="\n") as out:
            for row in read_records(raw_dir / "queries.jsonl", with_title=False):
                query_ids.add(row["_id"])
                write_jsonl(out, row)

        pairs = set()
        judged_queries = set()
        scores = set()
        with (raw_dir / "qrels.tsv").open(encoding="utf-8", newline="") as source:
            reader = csv.DictReader(source, delimiter="\t")
            if reader.fieldnames != ["query-id", "corpus-id", "score"]:
                raise ValueError("qrels.tsv: invalid header")
            with (stage / "benchmark/qrels.tsv").open("w", encoding="utf-8", newline="") as out:
                writer = csv.writer(out, delimiter="\t", lineterminator="\n")
                writer.writerow(reader.fieldnames)
                for line_number, row in enumerate(reader, start=2):
                    if None in row or any(row.get(field) is None for field in reader.fieldnames):
                        raise ValueError(f"qrels.tsv:{line_number}: expected three TSV columns")
                    query_id, document_id = row["query-id"], row["corpus-id"]
                    pair = (query_id, document_id)
                    if query_id not in query_ids or document_id not in document_ids:
                        raise ValueError(f"qrels.tsv:{line_number}: unknown query/document ID")
                    if pair in pairs:
                        raise ValueError(f"qrels.tsv:{line_number}: duplicate relevance pair")
                    try:
                        score = int(row["score"])
                    except ValueError as error:
                        raise ValueError(
                            f"qrels.tsv:{line_number}: expected an integer score"
                        ) from error
                    if score != 1:
                        raise ValueError(
                            f"qrels.tsv:{line_number}: expected binary positive judgments"
                        )
                    pairs.add(pair)
                    judged_queries.add(query_id)
                    scores.add(score)
                    writer.writerow([query_id, document_id, score])

        counts = {"documents": len(document_ids), "queries": len(query_ids), "qrels": len(pairs)}
        if counts != config["expected_counts"]:
            raise ValueError(
                f"Unexpected record counts: {counts}; expected {config['expected_counts']}"
            )
        if document_ids & query_ids:
            raise ValueError("Benchmark query IDs overlap corpus IDs (self-match leakage)")
        lengths.sort()
        stats = {
            "dataset": name,
            "counts": counts,
            "empty_titles": empty_titles,
            "empty_bodies": empty_bodies,
            "duplicate_bodies": len(document_ids) - len(body_hashes),
            "duplicate_documents": len(document_ids) - len(document_hashes),
            "queries_with_judgments": len(judged_queries),
            "relevance_scores": sorted(scores),
            "query_corpus_id_overlap": 0,
            "body_length_whitespace_words": {
                "min": lengths[0],
                "median": statistics.median(lengths),
                "p90": lengths[math.ceil(0.9 * len(lengths)) - 1],
                "max": lengths[-1],
            },
        }
        output_files = ["corpus.jsonl", "benchmark/queries.jsonl", "benchmark/qrels.tsv"]
        manifest = {
            "schema_version": 1,
            "dataset": name,
            "seed": config["seed"],
            "source": config["source"],
            "counts": counts,
            "files": {
                filename: {
                    "sha256": file_sha256(stage / filename),
                    "bytes": (stage / filename).stat().st_size,
                }
                for filename in output_files
            },
        }
        write_json(stage / "manifest.json", manifest)
        for filename in [*output_files, "manifest.json"]:
            destination = output_dir / filename
            destination.parent.mkdir(parents=True, exist_ok=True)
            os.replace(stage / filename, destination)

    report_dir.mkdir(parents=True, exist_ok=True)
    write_json(report_dir / f"{name}.json", stats)
    return stats
