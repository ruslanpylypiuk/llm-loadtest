"""Console table, Markdown and self-contained HTML reports."""

from __future__ import annotations

import html
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.table import Table

Level = dict[str, Any]


def _num(v: float | None, nd: int = 0) -> str:
    return "–" if v is None else f"{v:,.{nd}f}"


def _cost(v: float | None) -> str:
    return "–" if v is None else f"${v:,.2f}"


def _columns(results: dict[str, Any]) -> list[tuple[str, Callable[[Level], str]]]:
    cols: list[tuple[str, Callable[[Level], str]]] = [
        ("Concurrency", lambda lv: str(lv["concurrency"])),
        ("OK/Total", lambda lv: f"{lv['successful']}/{lv['requests']}"),
        ("Req/s", lambda lv: _num(lv["request_throughput"], 2)),
        ("Out tok/s", lambda lv: _num(lv["output_token_throughput"], 1)),
        ("TTFT p50", lambda lv: _num(lv["ttft_ms"]["p50"])),
        ("TTFT p99", lambda lv: _num(lv["ttft_ms"]["p99"])),
        ("ITL p50", lambda lv: _num(lv["itl_ms"]["p50"], 1)),
        ("ITL p99", lambda lv: _num(lv["itl_ms"]["p99"], 1)),
        ("E2E p50", lambda lv: _num(lv["e2e_ms"]["p50"])),
        ("E2E p99", lambda lv: _num(lv["e2e_ms"]["p99"])),
        ("Goodput", lambda lv: _num(lv["goodput"], 2)),
        ("SLO met", lambda lv: f"{lv['slo_attainment']:.0%}"),
    ]
    if any(lv.get("cost_per_1m_output_tokens") is not None for lv in results["levels"]):
        cols.append(("$/1M out tok", lambda lv: _cost(lv["cost_per_1m_output_tokens"])))
    return cols


def best_level(results: dict[str, Any]) -> Level | None:
    """Level with the highest goodput (ties → lower concurrency)."""
    levels = [lv for lv in results["levels"] if lv["goodput"] > 0]
    return max(levels, key=lambda lv: (lv["goodput"], -lv["concurrency"])) if levels else None


def _headline(results: dict[str, Any]) -> str:
    best = best_level(results)
    if best is None:
        return "No concurrency level met the SLO."
    return (
        f"Best goodput: {best['goodput']:.2f} req/s at concurrency {best['concurrency']} "
        f"({best['output_token_throughput']:.0f} output tok/s, SLO: {results['slo']})."
    )


# ---------------------------------------------------------------- console


def render_console(results: dict[str, Any], console: Console | None = None) -> None:
    console = console or Console()
    cfg = results["config"]
    mode = "stream" if cfg["stream"] else "no-stream"
    table = Table(
        title=(
            f"llm-loadtest · {cfg['model']} · {cfg['api']} · {mode}"
            f" · max_tokens={cfg['max_tokens']}"
        ),
        caption=f"latencies in ms · goodput in req/s · SLO: {results['slo']}",
        header_style="bold cyan",
    )
    cols = _columns(results)
    for name, _ in cols:
        table.add_column("Conc." if name == "Concurrency" else name, justify="right")
    best = best_level(results)
    for lv in results["levels"]:
        style = "bold green" if lv is best else ("red" if lv["failed"] else None)
        table.add_row(*(fn(lv) for _, fn in cols), style=style)
    console.print(table)
    console.print(_headline(results))
    for lv in results["levels"]:
        for err, count in lv["errors"].items():
            console.print(f"[red]c={lv['concurrency']}: {count}× {err}[/red]")


# ---------------------------------------------------------------- markdown

METRIC_NOTES = [
    ("TTFT", "time from sending the request to the first generated token"),
    ("ITL", "gap between consecutive streamed chunks (inter-token latency)"),
    ("TPOT", "(E2E − TTFT) / (output tokens − 1), per request"),
    ("E2E", "time from sending the request to the last byte"),
    ("Req/s, Out tok/s", "successful requests / output tokens per wall-clock second of the level"),
    ("Goodput", "requests per second that succeeded *and* met the SLO"),
    ("$/1M out tok", "GPU $/hour ÷ (output tok/s × 3600) × 1,000,000"),
]


def _config_lines(results: dict[str, Any]) -> list[tuple[str, str]]:
    cfg = results["config"]
    budget = []
    if cfg.get("requests"):
        budget.append(f"{cfg['requests']} requests")
    if cfg.get("duration_s"):
        budget.append(f"{cfg['duration_s']:g}s")
    return [
        ("Endpoint", cfg["base_url"]),
        ("Model", cfg["model"]),
        ("API", f"{cfg['api']} ({'streaming' if cfg['stream'] else 'non-streaming'})"),
        ("Concurrency sweep", ", ".join(map(str, cfg["concurrency"]))),
        ("Budget per level", " or ".join(budget)),
        ("max_tokens", str(cfg["max_tokens"])),
        ("SLO", results["slo"]),
        ("GPU $/hour", _cost(cfg.get("gpu_cost_per_hour"))),
        ("Started", results.get("started_at", "")),
        ("Tool", f"llm-loadtest {results.get('version', '')}"),
    ]


def _latency_rows(lv: Level) -> list[list[str]]:
    rows = []
    for key, label in (
        ("ttft_ms", "TTFT"),
        ("itl_ms", "ITL"),
        ("tpot_ms", "TPOT"),
        ("e2e_ms", "E2E"),
    ):
        d = lv[key]
        rows.append(
            [str(lv["concurrency"]), label] + [_num(d[s], 1) for s in ("mean", "p50", "p90", "p99")]
        )
    return rows


def render_markdown(results: dict[str, Any]) -> str:
    cols = _columns(results)
    out = [f"# LLM load test — `{results['config']['model']}`", "", f"**{_headline(results)}**", ""]
    out += ["| Setting | Value |", "|---|---|"]
    out += [f"| {k} | {v} |" for k, v in _config_lines(results)]
    out += ["", "## Summary", "", "_Latencies in ms; Req/s, Out tok/s and Goodput per second._", ""]
    out.append("| " + " | ".join(name for name, _ in cols) + " |")
    out.append("|" + "---:|" * len(cols))
    for lv in results["levels"]:
        out.append("| " + " | ".join(fn(lv) for _, fn in cols) + " |")
    out += ["", "## Latency distribution (ms)", ""]
    out += ["| Concurrency | Metric | mean | p50 | p90 | p99 |", "|---:|---|---:|---:|---:|---:|"]
    for lv in results["levels"]:
        out += ["| " + " | ".join(row) + " |" for row in _latency_rows(lv)]
    errors = [
        (lv["concurrency"], e, n) for lv in results["levels"] for e, n in lv["errors"].items()
    ]
    if errors:
        out += ["", "## Errors", "", "| Concurrency | Count | Error |", "|---:|---:|---|"]
        out += [f"| {c} | {n} | `{e}` |" for c, e, n in errors]
    out += ["", "## Metric definitions", ""]
    out += [f"- **{k}** — {v}" for k, v in METRIC_NOTES]
    return "\n".join(out) + "\n"


# ---------------------------------------------------------------- html

_COLORS = ["#4f46e5", "#e11d48", "#059669", "#d97706"]


def svg_line_chart(
    title: str,
    xs: list[Any],
    series: dict[str, list[float | None]],
    width: int = 520,
    height: int = 260,
) -> str:
    """Tiny dependency-free SVG line chart with categorical x-axis."""
    pl, pr, pt, pb = 64, 16, 32, 40
    vals = [v for s in series.values() for v in s if v is not None]
    ymax = (max(vals) if vals else 1.0) * 1.1 or 1.0
    n = len(xs)
    iw, ih = width - pl - pr, height - pt - pb
    fmt = ",.0f" if ymax >= 10 else ",.2f"

    def px(i: int) -> float:
        return pl + (i * iw / (n - 1) if n > 1 else iw / 2)

    def py(v: float) -> float:
        return pt + ih - v / ymax * ih

    p = [
        f'<svg viewBox="0 0 {width} {height}" role="img" aria-label="{html.escape(title)}">',
        f'<text x="{width / 2}" y="18" text-anchor="middle" class="t">{html.escape(title)}</text>',
    ]
    for k in range(5):
        v = ymax * k / 4
        y = py(v)
        p.append(f'<line x1="{pl}" x2="{width - pr}" y1="{y:.1f}" y2="{y:.1f}" class="g"/>')
        p.append(f'<text x="{pl - 6}" y="{y + 4:.1f}" text-anchor="end">{v:{fmt}}</text>')
    for i, x in enumerate(xs):
        p.append(f'<text x="{px(i):.1f}" y="{height - pb + 16}" text-anchor="middle">{x}</text>')
    p.append(f'<text x="{pl + iw / 2}" y="{height - 6}" text-anchor="middle">concurrency</text>')
    for j, (name, ys) in enumerate(series.items()):
        color = _COLORS[j % len(_COLORS)]
        pts = [(px(i), py(v)) for i, v in enumerate(ys) if v is not None]
        coords = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
        p.append(f'<polyline points="{coords}" fill="none" stroke="{color}" stroke-width="2"/>')
        p += [f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3" fill="{color}"/>' for x, y in pts]
        lx = pl + 8 + j * 130
        p.append(f'<rect x="{lx}" y="{pt - 2}" width="10" height="10" fill="{color}"/>')
        p.append(f'<text x="{lx + 14}" y="{pt + 7}">{html.escape(name)}</text>')
    p.append("</svg>")
    return "".join(p)


_CSS = """
body{font:14px/1.5 system-ui,-apple-system,Segoe UI,sans-serif;margin:2rem auto;max-width:1150px;
color:#111827;padding:0 1rem}h1{font-size:1.5rem}h2{margin-top:2rem;font-size:1.15rem}
table{border-collapse:collapse;width:100%;margin:.5rem 0}th,td{padding:.35rem .6rem;
border-bottom:1px solid #e5e7eb;text-align:right;white-space:nowrap}th{background:#f9fafb}
td:first-child,th:first-child{text-align:left}tr.best td{background:#ecfdf5;font-weight:600}
.cfg td{text-align:left}.headline{padding:.75rem 1rem;background:#eef2ff;border-radius:8px}
.charts{display:grid;grid-template-columns:repeat(auto-fit,minmax(460px,1fr));gap:1rem}
svg{width:100%;height:auto;border:1px solid #e5e7eb;border-radius:8px;font-size:11px;fill:#374151}
svg .g{stroke:#e5e7eb}svg .t{font-size:13px;font-weight:600}code{background:#f3f4f6;padding:0 .3rem}
"""


def _html_table(headers: list[str], rows: list[list[str]], classes: list[str] | None = None) -> str:
    head = "".join(f"<th>{html.escape(h)}</th>" for h in headers)
    body = []
    for i, row in enumerate(rows):
        cls = f' class="{classes[i]}"' if classes and classes[i] else ""
        body.append(f"<tr{cls}>" + "".join(f"<td>{html.escape(c)}</td>" for c in row) + "</tr>")
    return f"<table><thead><tr>{head}</tr></thead><tbody>{''.join(body)}</tbody></table>"


def render_html(results: dict[str, Any]) -> str:
    levels = results["levels"]
    cols = _columns(results)
    best = best_level(results)
    xs = [lv["concurrency"] for lv in levels]
    charts = [
        svg_line_chart(
            "Throughput",
            xs,
            {"output tok/s": [lv["output_token_throughput"] for lv in levels]},
        ),
        svg_line_chart(
            "Requests/s: total vs goodput",
            xs,
            {
                "total": [lv["request_throughput"] for lv in levels],
                "goodput": [lv["goodput"] for lv in levels],
            },
        ),
        svg_line_chart(
            "TTFT (ms)",
            xs,
            {
                "p50": [lv["ttft_ms"]["p50"] for lv in levels],
                "p99": [lv["ttft_ms"]["p99"] for lv in levels],
            },
        ),
        svg_line_chart(
            "ITL (ms)",
            xs,
            {
                "p50": [lv["itl_ms"]["p50"] for lv in levels],
                "p99": [lv["itl_ms"]["p99"] for lv in levels],
            },
        ),
    ]
    summary = _html_table(
        [n for n, _ in cols],
        [[fn(lv) for _, fn in cols] for lv in levels],
        ["best" if lv is best else "" for lv in levels],
    )
    latency = _html_table(
        ["Concurrency", "Metric", "mean", "p50", "p90", "p99"],
        [row for lv in levels for row in _latency_rows(lv)],
    )
    cfg_rows = "".join(
        f"<tr><th>{html.escape(k)}</th><td>{html.escape(str(v))}</td></tr>"
        for k, v in _config_lines(results)
    )
    notes = "".join(f"<li><b>{html.escape(k)}</b> — {html.escape(v)}</li>" for k, v in METRIC_NOTES)
    title = f"LLM load test — {results['config']['model']}"
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>{html.escape(title)}</title>
<meta name="viewport" content="width=device-width,initial-scale=1"><style>{_CSS}</style></head>
<body><h1>{html.escape(title)}</h1>
<p class="headline">{html.escape(_headline(results))}</p>
<h2>Summary</h2>{summary}
<div class="charts">{"".join(charts)}</div>
<h2>Latency distribution (ms)</h2>{latency}
<h2>Configuration</h2><table class="cfg">{cfg_rows}</table>
<h2>Metric definitions</h2><ul>{notes}</ul>
</body></html>
"""


# ---------------------------------------------------------------- files


def write_reports(
    results: dict[str, Any], out_dir: str | Path, formats: list[str], write_json: bool = True
) -> list[Path]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    if write_json:
        p = out / "results.json"
        p.write_text(json.dumps(results, indent=2), encoding="utf-8")
        written.append(p)
    renderers = {"md": ("report.md", render_markdown), "html": ("report.html", render_html)}
    for fmt in formats:
        if fmt not in renderers:
            raise ValueError(f"unknown report format {fmt!r} (expected md, html)")
        name, fn = renderers[fmt]
        p = out / name
        p.write_text(fn(results), encoding="utf-8")
        written.append(p)
    return written
