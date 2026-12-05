"""Integrity, relevance links, and deterministic preparation on a tiny corpus."""

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from src.data.prepare import download_file, file_sha256, prepare_corpus


class CorpusPreparationTests(unittest.TestCase):
    def setUp(self) -> None:
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.source = self.root / "source"
        self.source.mkdir()
        self.records = [
            {
                "_id": "1",
                "title": "Keep /usr/LOCAL",
                "text": "Unicode: ё\n\tprintf '%s\\n' \"$HOME\"",
            },
            {"_id": "2", "title": "Another question", "text": "Some shell problem."},
        ]
        self.write_rows("corpus.jsonl", self.records)
        self.write_rows("queries.jsonl", [{"_id": "101", "text": "Where should software go?"}])
        (self.source / "qrels.tsv").write_text(
            "query-id\tcorpus-id\tscore\n101\t1\t1\n", encoding="utf-8"
        )
        self.config_path = self.root / "corpus.json"
        self.refresh_config()

    def write_rows(self, filename: str, rows: list[dict]) -> None:
        (self.source / filename).write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
            encoding="utf-8",
        )

    def refresh_config(self) -> None:
        config = {
            "dataset": "fixture",
            "seed": 20260605,
            "source": {
                "revision": "fixture-v1",
                "files": {
                    name: {
                        "url": (self.source / name).as_uri(),
                        "sha256": file_sha256(self.source / name),
                    }
                    for name in ("corpus.jsonl", "queries.jsonl", "qrels.tsv")
                },
            },
            "expected_counts": {"documents": 2, "queries": 1, "qrels": 1},
        }
        self.config_path.write_text(json.dumps(config), encoding="utf-8")

    def prepare(self) -> dict:
        with contextlib.redirect_stdout(io.StringIO()):
            return prepare_corpus(self.config_path, self.root / "data", self.root / "artifacts")

    def test_preparation_preserves_text_and_is_byte_identical_on_repeat(self) -> None:
        stats = self.prepare()
        processed = self.root / "data/processed/fixture"
        files = [path for path in processed.rglob("*") if path.is_file()]
        first = {path.relative_to(processed): path.read_bytes() for path in files}
        report = self.root / "artifacts/data/fixture.json"
        first_report = report.read_bytes()
        self.assertEqual(self.prepare(), stats)
        self.assertEqual(first, {path.relative_to(processed): path.read_bytes() for path in files})
        self.assertEqual(first_report, report.read_bytes())
        rows = [json.loads(line) for line in (processed / "corpus.jsonl").read_text().splitlines()]
        self.assertEqual(rows[0]["text"], self.records[0]["text"])
        self.assertEqual(rows[0]["title"], self.records[0]["title"])
        self.assertEqual(rows[0]["url"], "https://unix.stackexchange.com/questions/1")
        self.assertTrue((processed / "benchmark/qrels.tsv").is_file())
        manifest = json.loads((processed / "manifest.json").read_text())
        for name, metadata in manifest["files"].items():
            self.assertEqual(file_sha256(processed / name), metadata["sha256"])

    def test_corrupted_cache_is_rejected_without_changing_processed_data(self) -> None:
        self.prepare()
        output = self.root / "data/processed/fixture/corpus.jsonl"
        expected = output.read_bytes()
        (self.root / "data/raw/fixture/corpus.jsonl").write_text("corrupted", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "SHA256 mismatch"):
            self.prepare()
        self.assertEqual(output.read_bytes(), expected)

    def test_dangling_relevance_reference_cannot_publish_outputs(self) -> None:
        (self.source / "qrels.tsv").write_text(
            "query-id\tcorpus-id\tscore\n101\t999\t1\n", encoding="utf-8"
        )
        self.refresh_config()
        with self.assertRaisesRegex(ValueError, "unknown query/document ID"):
            self.prepare()
        self.assertFalse((self.root / "data/processed/fixture/corpus.jsonl").exists())

    def test_invalid_queries_and_duplicate_ids_are_rejected(self) -> None:
        self.write_rows("queries.jsonl", [{"_id": "101", "title": "not a query", "text": " "}])
        self.refresh_config()
        with self.assertRaisesRegex(ValueError, "empty document/query"):
            self.prepare()

        self.write_rows("corpus.jsonl", [self.records[0], self.records[0]])
        self.refresh_config()
        # Clear only this test's verified cache so the changed fixture is downloaded.
        for path in (self.root / "data/raw/fixture").iterdir():
            path.unlink()
        with self.assertRaisesRegex(ValueError, "duplicate ID"):
            self.prepare()

    def test_bad_download_checksum_leaves_no_cache_or_temporary_file(self) -> None:
        destination = self.root / "cache/corpus.jsonl"
        with self.assertRaisesRegex(ValueError, "SHA256 mismatch"):
            download_file((self.source / "corpus.jsonl").as_uri(), destination, "0" * 64)
        self.assertFalse(destination.exists())
        self.assertEqual(list(destination.parent.iterdir()), [])

    def test_incomplete_relevance_row_reports_its_line(self) -> None:
        (self.source / "qrels.tsv").write_text(
            "query-id\tcorpus-id\tscore\n101\t1\n", encoding="utf-8"
        )
        self.refresh_config()
        with self.assertRaisesRegex(ValueError, "qrels.tsv:2: expected three TSV columns"):
            self.prepare()


if __name__ == "__main__":
    unittest.main()
