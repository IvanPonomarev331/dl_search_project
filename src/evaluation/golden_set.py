"""Read project queries and judgments, keeping missing grades distinct from zero."""

import csv
import json
from pathlib import Path


def read_queries(path: Path) -> list[dict]:
    """Validate the manual query set and retain its original order and provenance."""
    queries = []
    seen = set()
    with path.open(encoding="utf-8-sig") as source:
        for line_number, line in enumerate(source, 1):
            location = f"{path}:{line_number}"
            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"{location}: invalid JSON") from error
            if not isinstance(row, dict):
                raise ValueError(f"{location}: expected a query object")
            for field in ("_id", "text", "source"):
                if field == "source" and field not in row:
                    continue
                if not isinstance(row.get(field), str) or not row[field].strip():
                    raise ValueError(f"{location}: expected a nonempty string for {field}")
            if row.get("split") not in ("dev", "test"):
                raise ValueError(f"{location}: expected split dev or test")
            query_id = row["_id"]
            if any(char in query_id for char in "\t\r\n"):
                raise ValueError(f"{location}: query ID cannot contain TSV delimiters")
            if query_id in seen:
                raise ValueError(f"{location}: duplicate query ID {query_id!r}")
            seen.add(query_id)
            queries.append(row)
    if not queries:
        raise ValueError(f"{path}: no queries")
    return queries


def read_qrels(
    paths: list[Path], query_ids: set[str], document_ids: set[str]
) -> dict[str, dict[str, int]]:
    """Merge disjoint TSV exports or read the original binary benchmark qrels."""
    relevance = {}
    for path in paths:
        with path.open(encoding="utf-8-sig", newline="") as source:
            reader = csv.reader(source, delimiter="\t", strict=True)
            try:
                if next(reader, None) != ["query-id", "corpus-id", "score"]:
                    raise ValueError(f"{path}: expected TSV header query-id, corpus-id, score")
                for row in reader:
                    location = f"{path}:{reader.line_num}"
                    if len(row) != 3 or not all(field.strip() for field in row):
                        raise ValueError(f"{location}: expected three nonempty TSV fields")
                    query, doc, score = row
                    if query not in query_ids:
                        raise ValueError(f"{location}: unknown query ID {query!r}")
                    if doc not in document_ids:
                        raise ValueError(f"{location}: unknown document ID {doc!r}")
                    if score not in ("0", "1", "2"):
                        raise ValueError(f"{location}: expected score 0, 1 or 2")
                    labels = relevance.setdefault(query, {})
                    if doc in labels:
                        raise ValueError(f"{location}: duplicate judgment for {query!r}, {doc!r}")
                    labels[doc] = int(score)
            except csv.Error as error:
                raise ValueError(f"{path}:{reader.line_num}: invalid TSV") from error
    return relevance


def coverage(queries: list[dict], relevance: dict, expected: set[tuple[str, str]]) -> dict:
    """Count judged pool entries separately from valid judgments outside the pool."""
    split_by_id = {q["_id"]: q["split"] for q in queries}
    judged = {(query, doc) for query, docs in relevance.items() for doc in docs}

    def counts(pool, labels):
        return {
            "expected": len(pool),
            "judged": len(pool & labels),
            "missing": len(pool - labels),
            "extra": len(labels - pool),
            "complete": pool <= labels,
        }

    by_split = {}
    for split in sorted(set(split_by_id.values())):
        pool = {pair for pair in expected if split_by_id[pair[0]] == split}
        labels = {pair for pair in judged if split_by_id[pair[0]] == split}
        by_split[split] = counts(pool, labels)
    return {**counts(expected, judged), "by_split": by_split, "missing_pairs": sorted(expected - judged)}
