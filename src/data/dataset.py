"""PyTorch access to the prepared Unix question corpus."""

import json
from pathlib import Path

from torch.utils.data import Dataset


class UnixCorpusDataset(Dataset[dict[str, str]]):
    """Keep the corpus in memory and return untokenized question records."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._records: list[dict[str, str]] = []
        seen_ids: set[str] = set()

        with self.path.open(encoding="utf-8") as source:
            for line_number, line in enumerate(source, start=1):
                location = f"{self.path}:{line_number}"
                try:
                    record = json.loads(line)
                except json.JSONDecodeError as error:
                    raise ValueError(f"{location}: invalid JSON: {error.msg}") from error

                if not isinstance(record, dict):
                    raise ValueError(f"{location}: expected a JSON object")
                for field in ("_id", "title", "text", "url"):
                    if not isinstance(record.get(field), str):
                        raise ValueError(f"{location}: {field!r} must be a string")
                if not record["_id"].strip():
                    raise ValueError(f"{location}: '_id' must not be empty")
                if not record["title"].strip() and not record["text"].strip():
                    raise ValueError(f"{location}: both title and text are empty")
                if record["_id"] in seen_ids:
                    raise ValueError(f"{location}: duplicate document ID {record['_id']!r}")

                seen_ids.add(record["_id"])
                self._records.append(
                    {field: record[field] for field in ("_id", "title", "text", "url")}
                )

    def __len__(self) -> int:
        return len(self._records)

    def __getitem__(self, index: int) -> dict[str, str]:
        record = self._records[index].copy()
        record["search_text"] = record["title"] + "\n\n" + record["text"]
        return record
