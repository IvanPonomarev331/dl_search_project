"""Reproducible, dependency-free SVG for the IVF-Flat grid."""

import csv
import math
from collections import defaultdict
from pathlib import Path


def _number(value):
    return f"{value:.4g}".replace(".", ",")


def _x_axis(values):
    """Expand small scan fractions and short latencies with a log scale."""
    lo, hi = min(values), max(values)
    if lo <= 0 or hi < 2 * lo:
        hi = hi or 1
        return lambda x: x / hi, [hi * i / 5 for i in range(6)], ""
    start, end = math.log10(lo), math.log10(hi)
    steps = (1, 1.5, 2, 3, 5, 7) if end - start < 1.5 else (1, 2, 5)
    ticks = [s * 10**i for i in range(math.floor(start), math.ceil(end) + 1)
             for s in steps if lo * .9 <= s * 10**i <= hi * 1.1]
    start, end = min(start, math.log10(ticks[0])), max(end, math.log10(ticks[-1]))
    return lambda x: (math.log10(x) - start) / (end - start), ticks, " · лог. шкала"


def write_ivf_plot(directory: Path) -> None:
    """Read benchmark.csv and draw both panels in tradeoffs.svg."""
    with (directory / "benchmark.csv").open(encoding="utf-8", newline="") as src:
        rows = list(csv.DictReader(src))
    exact = [r for r in rows if r["backend"] == "exact"]
    groups = defaultdict(list)
    for row in rows:
        if row["backend"] == "ivf":
            groups[int(row["nlist"])].append(row)
    if len(exact) != 1 or not groups:
        raise ValueError("Expected one exact reference and at least one IVF configuration")
    colors = ("#0067a8", "#ce5108", "#7243b8", "#008372")
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1240" height="570" viewBox="0 0 1240 570" '
        'font-family="Arial, sans-serif" fill="#192d43" font-size="16">',
        '<title>IVF-Flat. Полнота поиска и качество после переранжирования</title>',
        '<rect width="1240" height="570" fill="white"/>',
    ]
    add = svg.append

    def text(x, y, label, style="", anchor="middle"):
        add(f'<text x="{x:.2f}" y="{y:.2f}" text-anchor="{anchor}" {style}>{label}</text>')

    def diamond(x, y):
        add(f'<path d="M{x:.2f},{y:.2f}m0,-8 8,8 -8,8 -8,-8z" fill="#192d43"/>')

    probes = sorted({int(r["nprobe"]) for r in rows if r["backend"] == "ivf"})
    text(32, 38, "IVF-Flat", 'font-size="26" font-weight="bold"', "start")
    text(32, 72, "Точки на каждой линии идут по возрастанию nprobe = "
         + ", ".join(map(str, probes)), anchor="start")
    text(590, 40, "nlist", 'font-weight="bold"')
    series = sorted(groups.items())
    for i, (nlist, data) in enumerate(series):
        data.sort(key=lambda r: int(r["nprobe"]))
        x = 630 + 370 * i / len(series)
        color = colors[i % len(colors)]
        add(f'<path d="M{x},34h26" stroke="{color}" stroke-width="3"/>')
        add(f'<circle cx="{x + 13}" cy="34" r="5" fill="{color}"/>')
        text(x + 33, 40, nlist, anchor="start")
    diamond(1032, 34)
    text(1050, 40, "Точный поиск", anchor="start")
    add('<path d="M32,95h1176" stroke="#bfcedb"/>')

    def panel(left, title, xlabel, xfield, yfield, multiplier):
        xs = [float(r[xfield]) * multiplier for r in rows]
        ys = [float(r[yfield]) for r in rows]
        scale, ticks, note = _x_axis(xs)
        low, high = 0, 1
        if yfield != "recall@100":
            low, high = math.floor(min(ys) * 100) / 100, math.ceil(max(ys) * 100) / 100
            if low == high:
                low, high = max(0, low - .01), min(1, high + .01)
        text(left + 245, 139, title, 'font-weight="bold" font-size="21"')
        text(left + 245, 548, xlabel + note, 'font-size="17"')
        for i in range(6):
            y = 470 - 60 * i
            add(f'<path d="M{left},{y}h490" stroke="#ccd7e1"/>')
            text(left - 14, y + 5, _number(low + (high - low) * i / 5), anchor="end")
        for tick in ticks:
            x = left + 490 * scale(tick)
            add(f'<path d="M{x:.2f},170v300" stroke="#e1e8ef"/>')
            text(x, 501, _number(tick))

        def point(r):
            x = left + 490 * scale(float(r[xfield]) * multiplier)
            y = 470 - 300 * (float(r[yfield]) - low) / (high - low)
            return round(x, 2), round(y, 2)

        for i, (nlist, data) in enumerate(series):
            color = colors[i % len(colors)]
            points = " ".join(f"{x},{y}" for x, y in map(point, data))
            add(f'<polyline points="{points}" stroke="{color}" fill="none" stroke-width="2.5"/>')
            for row in data:
                x, y = point(row)
                add(f'<circle cx="{x}" cy="{y}" r="4.6" fill="{color}" stroke="white">'
                    f'<title>nlist={nlist}, nprobe={int(row["nprobe"])} · '
                    f'{_number(float(row[xfield]) * multiplier)} · {_number(float(row[yfield]))}'
                    '</title></circle>')
        diamond(*point(exact[0]))

    panel(83, "Recall@100 относительно точного поиска", "Доля просмотренных документов, %",
          "scan_fraction", "recall@100", 100)
    panel(702, "nDCG@10 после MiniLM", "Медиана времени векторного поиска, мс",
          "median_ms", "rerank_ndcg@10", 1)
    add('</svg>')
    (directory / "tradeoffs.svg").write_text("\n".join(svg) + "\n", encoding="utf-8")
