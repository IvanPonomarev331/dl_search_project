"""Generate a Markdown shortlist for manual analysis of measured search failures."""

import html
import re
from pathlib import Path


def _text(value):
    """Keep shell syntax, links and literal HTML from breaking Markdown tables."""
    plain = html.escape(" ".join(value.split()), quote=False)
    return re.sub(r"([\\`*_|\[\]~])", r"\\\1", plain)


def _trace(rrf, final):
    if rrf is None:
        return "Не вошёл в выдачу RRF"
    if final is None:
        return "Остался за пределами кандидатов MiniLM"
    if rrf <= 10 < final:
        return "Выпал из топ-10 после MiniLM"
    if final > 10:
        return "Вне топ-10 на обоих этапах"
    if rrf > 10:
        return "Попал в топ-10 после MiniLM"
    return "Остался в топ-10"


def write_errors(
    directory: Path, rows: dict[str, list[dict]], relevance: dict[str, dict[str, int]],
    documents: dict[str, dict[str, str]],
) -> None:
    """Select up to five queries per criterion, sharing one detail block per query."""
    runs = {method: {r["query_id"]: r for r in results} for method, results in rows.items()}
    final = runs["rerank"]
    excluded = sorted(q for q in final if not any(v > 0 for v in relevance.get(q, {}).values()))
    eligible = final.keys() - set(excluded)
    baseline = {q: runs["bm25"][q]["nDCG@10"] for q in eligible}
    delta = {q: final[q]["nDCG@10"] - baseline[q] for q in eligible}
    worst = sorted(eligible, key=lambda q: (final[q]["nDCG@10"], delta[q], q))[:5]
    drops = sorted((q for q in eligible if delta[q] < 0), key=lambda q: (delta[q], q))[:5]

    lines = [
        "# Запросы для ручного разбора", "",
        "Δ — разность nDCG@10 между финальной выдачей MiniLM и BM25. "
        "При равных значениях финальной метрики выше стоит запрос с большей потерей.", "",
        f"Исключено запросов без положительных оценок — {len(excluded)}.",
    ]
    if excluded:
        lines.append("Их ID — " + ", ".join(map(_text, excluded)) + ".")
    for title, selected in (("Самые низкие nDCG@10", worst), ("Падения относительно BM25", drops)):
        lines.extend(["", f"## {title}", ""])
        if not selected:
            lines.append("Нет подходящих запросов.")
            continue
        lines.extend(["| ID запроса | BM25 | MiniLM | Δ |", "|---|---:|---:|---:|"])
        for q in selected:
            lines.append(f"| {_text(q)} | {baseline[q]:.4f} | {final[q]['nDCG@10']:.4f} | "
                         f"{delta[q]:+.4f} |")

    def link(doc):
        record = documents[doc]
        return f"[{_text(doc)} · {_text(record['title'])}]({record['url']})"

    if worst:
        lines.extend(["", "## Документы и позиции", "",
                      "Позиции отсчитываются с единицы. Прочерк означает отсутствие документа "
                      "в выдаче этапа. Отсутствие оценки не означает нерелевантность."])
    for q in dict.fromkeys(worst + drops):
        labels = relevance[q]
        lines.extend([
            "", f"### {_text(q)}", "", f"**Запрос** {_text(final[q]['query'])}", "",
            "| Релевантный документ | Оценка | BM25 | Dense | RRF | MiniLM | Наблюдение |",
            "|---|---:|---:|---:|---:|---:|---|",
        ])
        positives = [doc for doc, grade in labels.items() if grade > 0]
        for doc in sorted(positives, key=lambda d: (-labels[d], d)):
            positions = [runs[m][q]["positive_ranks"].get(doc)
                         for m in ("bm25", "dense", "rrf", "rerank")]
            ranks = " | ".join(str(rank) if rank is not None else "—" for rank in positions)
            lines.append(f"| {link(doc)} | {labels[doc]} | {ranks} | {_trace(*positions[2:])} |")
        lines.extend(["", "**Начало финальной выдачи**", ""])
        for rank, hit in enumerate(final[q]["top10"][:3], 1):
            doc = hit["document_id"]
            grade = f"оценка {labels[doc]}" if doc in labels else "нет оценки"
            lines.append(f"{rank}. {link(doc)} — {grade}")
        if not final[q]["top10"]:
            lines.append("Пустая выдача.")

    directory.mkdir(parents=True, exist_ok=True)
    (directory / "errors.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
