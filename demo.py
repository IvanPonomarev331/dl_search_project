"""Compare four live rankings after running python main.py reproduce."""

import argparse
import json
import shutil
import textwrap
from pathlib import Path

from src.evaluation.golden_set import read_qrels, read_queries
from src.retrieval.pipeline import _hybrid, load_index


ROOT = Path(__file__).resolve().parent
ANNOTATIONS = ROOT / "data/annotations"
QUERY_FILE = ANNOTATIONS / "queries.jsonl"
METHODS = {"bm25": "BM25", "dense": "E5", "rrf": "RRF", "rerank": "MiniLM"}


def show_results(text, query_id, runs, documents, grades):
    width = shutil.get_terminal_size((110, 24)).columns
    print()
    print(textwrap.fill(f"{query_id or 'Свободный запрос'}  ·  {text}", width))
    if query_id:
        print("0 — другая задача    1 — частичное совпадение    2 — та же задача")
    grade_header = "Балл  " if query_id else ""
    print(f"{'Метод':7}  №  {'ID':>6}  {grade_header}Заголовок")
    for method, name in METHODS.items():
        if not runs[method]:
            print(f"{name:7}  Нет совпадений")
        for rank, (doc_id, _) in enumerate(runs[method][:3], 1):
            prefix = f"{name if rank == 1 else '':7}  {rank}  {doc_id:>6}  "
            if query_id:
                prefix += f"{grades.get(doc_id, '—'):>4}  "
            print(textwrap.fill(documents[doc_id]["title"], width, initial_indent=prefix,
                                subsequent_indent=" " * len(prefix)))
    if query_id == "unix-013":
        positions = {
            method: rank
            for method in ("rrf", "rerank")
            for rank, (doc_id, _) in enumerate(runs[method], 1) if doc_id == "3109"
        }
        if len(positions) == 2:
            print(f"Позиция вопроса 3109  ·  RRF #{positions['rrf']} → MiniLM #{positions['rerank']}")


def query_batches(args, queries):
    if args.live:
        count = 0
        while count < 3:
            try:
                text = input(f"Запрос {count + 1}/3 > ").strip()
            except EOFError:
                print()
                return
            if text:
                yield [text]
                count += 1
    elif args.stepik:
        lines = sorted(QUERY_FILE.read_text(encoding="utf-8-sig").splitlines())
        ids = [json.loads(lines[n - 1])["_id"] for n in (3, 7, 13)]
        print("Строки 3, 7 и 13 после сортировки queries.jsonl  ·  " + ", ".join(ids))
        yield [queries[qid] for qid in ids]
    elif args.query:
        yield [args.query]
    else:
        yield ["keep SSH session running after disconnect", queries["unix-013"]]


def main():
    parser = argparse.ArgumentParser(description="Сравнить топ-3 BM25, E5, RRF и MiniLM.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("query", nargs="?", help="Один запрос в кавычках вместо двух примеров")
    mode.add_argument("--live", action="store_true", help="Ввести три запроса по очереди")
    mode.add_argument("--stepik", action="store_true", help="Показать строки 3, 7 и 13 после сортировки")
    args = parser.parse_args()
    if args.query is not None and not args.query.strip():
        parser.error("Нужен непустой запрос")

    queries = {q["_id"]: q["text"] for q in read_queries(QUERY_FILE)}
    ids = {text: qid for qid, text in queries.items()}
    index = load_index(ROOT)
    grades = read_qrels(
        [ANNOTATIONS / "qrels.tsv", ANNOTATIONS / "qrels_rerank.tsv"],
        set(queries), set(index.documents),
    )
    hybrid = _hybrid(ROOT, index, build=False, rerank=True)
    for texts in query_batches(args, queries):
        rankings = hybrid.rankings(texts, top_k=hybrid.depth)
        for text, runs in zip(texts, rankings, strict=True):
            query_id = ids.get(text)
            show_results(text, query_id, runs, index.documents, grades.get(query_id, {}))


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError) as error:
        raise SystemExit(str(error)) from error
