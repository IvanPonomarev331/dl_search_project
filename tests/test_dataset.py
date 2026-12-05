"""Check text preservation and the batching contract used by retrieval."""

import json
import re
import tempfile
import unittest
from pathlib import Path

import torch

from src.data.dataset import UnixCorpusDataset
from src.data.loader import create_corpus_loader


class CorpusDatasetTests(unittest.TestCase):
    def setUp(self) -> None:
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.path = Path(temporary.name) / "corpus.jsonl"

    def write_records(self, count: int = 5) -> list[dict[str, str]]:
        records = [
            {
                "_id": str(index),
                "title": f"Question {index}: /usr/LOCAL or /opt?",
                "text": "Keep CASE, Unicode: ё.\n\tprintf '%s\\n' \"$HOME\"  # code",
                "url": f"https://unix.stackexchange.com/questions/{index}",
            }
            for index in range(count)
        ]
        self.path.write_text(
            "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records),
            encoding="utf-8",
        )
        return records

    def test_text_is_preserved_and_items_cannot_mutate_the_corpus(self) -> None:
        records = self.write_records()
        dataset = UnixCorpusDataset(self.path)

        item = dataset[0]
        for field in ("_id", "title", "text", "url"):
            self.assertEqual(item[field], records[0][field])
        self.assertEqual(
            item["search_text"], records[0]["title"] + "\n\n" + records[0]["text"]
        )
        item["text"] = "changed by a caller"
        self.assertEqual(dataset[0]["text"], records[0]["text"])
        self.assertEqual(dataset[-1]["_id"], records[-1]["_id"])

    def test_batches_preserve_order_and_include_the_last_partial_batch(self) -> None:
        records = self.write_records(count=5)
        dataset = UnixCorpusDataset(self.path)
        batches = list(create_corpus_loader(dataset, batch_size=2))

        self.assertEqual([len(batch["_id"]) for batch in batches], [2, 2, 1])
        self.assertEqual(
            [document_id for batch in batches for document_id in batch["_id"]],
            [record["_id"] for record in records],
        )
        self.assertEqual(batches[0]["text"][0], records[0]["text"])
        self.assertIsInstance(batches[0]["search_text"], list)

    def test_shuffle_is_repeatable_without_consuming_the_global_torch_rng(self) -> None:
        self.write_records(count=17)
        dataset = UnixCorpusDataset(self.path)

        def ids(seed: int) -> list[str]:
            return [
                document_id
                for batch in create_corpus_loader(
                    dataset, batch_size=4, shuffle=True, seed=seed
                )
                for document_id in batch["_id"]
            ]

        rng_state = torch.get_rng_state().clone()
        order = ids(42)
        self.assertEqual(order, ids(42))
        self.assertNotEqual(order, ids(43))
        self.assertEqual(sorted(order, key=int), [str(index) for index in range(17)])
        self.assertTrue(torch.equal(rng_state, torch.get_rng_state()))

    def test_invalid_records_report_the_file_and_line(self) -> None:
        valid = self.write_records(count=1)[0]
        invalid_lines = [
            "{not valid JSON}",
            json.dumps(["not", "an", "object"]),
            json.dumps({key: value for key, value in valid.items() if key != "text"}),
            json.dumps({**valid, "_id": 12}),
            json.dumps({**valid, "_id": " "}),
            json.dumps({**valid, "title": " ", "text": "\n"}),
        ]
        for invalid_line in invalid_lines:
            with self.subTest(line=invalid_line):
                self.path.write_text(
                    json.dumps(valid) + "\n" + invalid_line + "\n", encoding="utf-8"
                )
                with self.assertRaisesRegex(ValueError, re.escape(str(self.path)) + ":2:"):
                    UnixCorpusDataset(self.path)

    def test_duplicate_ids_are_rejected_but_duplicate_texts_are_preserved(self) -> None:
        records = self.write_records(count=2)
        self.assertEqual(len(UnixCorpusDataset(self.path)), 2)
        records[1]["_id"] = records[0]["_id"]
        self.path.write_text(
            "".join(json.dumps(record) + "\n" for record in records), encoding="utf-8"
        )
        with self.assertRaisesRegex(ValueError, r":2: duplicate document ID"):
            UnixCorpusDataset(self.path)


if __name__ == "__main__":
    unittest.main()
