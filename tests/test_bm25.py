"""Verify scoring, persistence, and CLI use of the BM25 index."""

import contextlib
import io
import json
import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import main
from src.search.bm25 import BM25Index, tokenize


def question(doc_id: str, title: str, text: str = "") -> dict[str, str]:
    return {
        "_id": doc_id,
        "title": title,
        "text": text,
        "url": f"https://unix.stackexchange.com/questions/{doc_id}",
        "search_text": title + "\n\n" + text,
    }


class BM25Tests(unittest.TestCase):
    def test_scoring_matches_hand_calculated_scores(self) -> None:
        index = BM25Index.build(
            [question("1", "cat", "cat tools"), question("2", "cat"), question("3", "dog tools")]
        )
        self.assertEqual(index.postings["cat"], {"1": 2, "2": 1})
        self.assertEqual(index.average_length, 2)

        results = index.search("cat")
        self.assertEqual([doc_id for doc_id, _ in results], ["2", "1"])
        self.assertAlmostEqual(results[0][1], math.log(1.6) * 40 / 31)
        self.assertAlmostEqual(results[1][1], math.log(1.6) * 16 / 13)
        self.assertAlmostEqual(index.search("dog")[0][1], math.log(8 / 3))
        self.assertEqual(index.search("CAT cat"), results)

    def test_tokenizer_adds_paths_and_flags_to_word_tokens(self) -> None:
        self.assertEqual(
            tokenize("RSYNC --exclude=/etc/fstab. -X"),
            ["rsync", "exclude", "etc", "fstab", "x", "--exclude", "/etc/fstab", "-X"],
        )
        index = BM25Index.build(
            [question("1", "Switch -x"), question("2", "Switch -X")]
        )
        self.assertEqual([doc_id for doc_id, _ in index.search("-X")], ["2", "1"])

    def test_ties_limit_and_queries_without_matching_terms(self) -> None:
        index = BM25Index.build([question("3", "shell"), question("1", "shell")])
        self.assertEqual([doc_id for doc_id, _ in index.search("shell")], ["1", "3"])
        self.assertEqual(len(index.search("shell", limit=1)), 1)
        for query in ("", "  ???  ", "unseen"):
            self.assertEqual(index.search(query), [])
        self.assertEqual(BM25Index.build([]).search("shell"), [])
        with self.assertRaisesRegex(ValueError, "at least 1"):
            index.search("shell", limit=0)

    def test_index_round_trip_and_repeatable_save(self) -> None:
        index = BM25Index.build([question("1", "Доступ к /etc/fstab")])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "nested" / "bm25.json.gz"
            index.save(path)
            first = path.read_bytes()
            loaded = BM25Index.load(path)
            self.assertEqual(loaded.documents, index.documents)
            self.assertEqual(loaded.postings, index.postings)
            self.assertEqual(loaded.search("/etc/fstab"), index.search("/etc/fstab"))
            index.save(path)
            self.assertEqual(path.read_bytes(), first)


class BM25CLITests(unittest.TestCase):
    def setUp(self) -> None:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        (self.root / "configs").mkdir()
        (self.root / "configs/corpus.json").write_text(
            json.dumps({"dataset": "fixture"}), encoding="utf-8"
        )
        self.corpus_path = self.root / "data/processed/fixture/corpus.jsonl"
        self.index_path = self.root / "artifacts/indexes/fixture/bm25.json.gz"

    def run_command(self, *args: str) -> tuple[int, str, str]:
        stdout, stderr = io.StringIO(), io.StringIO()
        with (
            patch.object(main, "PROJECT_ROOT", self.root),
            patch("sys.argv", ["main.py", *args]),
            contextlib.redirect_stdout(stdout),
            contextlib.redirect_stderr(stderr),
        ):
            status = main.main()
        return status, stdout.getvalue(), stderr.getvalue()

    def test_build_and_search_use_prepared_corpus_and_saved_index(self) -> None:
        self.corpus_path.parent.mkdir(parents=True)
        records = [question("1", "Configure mounts", "Edit /etc/fstab"), question("2", "Use sed")]
        for record in records:
            del record["search_text"]
        self.corpus_path.write_text(
            "".join(json.dumps(record) + "\n" for record in records), encoding="utf-8"
        )
        status, stdout, stderr = self.run_command("build-index")
        self.assertEqual(status, 0, stderr)
        self.assertIn("Indexed 2 documents", stdout)
        self.assertTrue(self.index_path.is_file())

        self.corpus_path.unlink()
        status, stdout, stderr = self.run_command("search", "/etc/fstab", "--limit", "1")
        self.assertEqual(status, 0, stderr)
        self.assertIn("1. Configure mounts", stdout)
        self.assertIn("[id=1, score=", stdout)
        self.assertIn(records[0]["url"], stdout)
        self.assertNotIn("Use sed", stdout)

        status, stdout, stderr = self.run_command("search", "missing-term")
        self.assertEqual(status, 0, stderr)
        self.assertEqual(stdout.strip(), "No matching documents.")

    def test_missing_files_report_the_preceding_command(self) -> None:
        for args, expected in (
            (("build-index",), "Run prepare-data first."),
            (("search", "sed"), "Run build-index first."),
        ):
            with self.subTest(args=args):
                status, _, stderr = self.run_command(*args)
                self.assertEqual(status, 1)
                self.assertIn(expected, stderr)

    def test_unreadable_index_reports_how_to_rebuild(self) -> None:
        self.index_path.parent.mkdir(parents=True)
        self.index_path.write_bytes(b"broken index")
        status, _, stderr = self.run_command("search", "sed")
        self.assertEqual(status, 1)
        self.assertIn("Run build-index again.", stderr)


if __name__ == "__main__":
    unittest.main()
