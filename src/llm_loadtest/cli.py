"""`llm-loadtest` command-line interface."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.progress import BarColumn, MofNCompleteColumn, Progress, TextColumn, TimeElapsedColumn

from . import __version__
from .dataset import load_jsonl, synthetic_prompts
from .metrics import SLO
from .report import render_console, write_reports
from .runner import RunConfig, run_sweep

app = typer.Typer(
    add_completion=False,
    no_args_is_help=True,
    help="Load-test any OpenAI-compatible LLM endpoint (vLLM, TGI, Ollama, OpenAI, gateways).",
)
console = Console()


def _version(value: bool) -> None:
    if value:
        console.print(f"llm-loadtest {__version__}")
        raise typer.Exit()


@app.callback()
def main(
    version: Annotated[
        bool, typer.Option("--version", callback=_version, is_eager=True, help="Show version.")
    ] = False,
) -> None:
    """Load-test any OpenAI-compatible LLM endpoint."""


def _ints(value: str) -> list[int]:
    try:
        levels = [int(x) for x in value.replace(" ", "").split(",") if x]
    except ValueError as exc:
        raise typer.BadParameter("use a comma-separated list, e.g. 1,4,16") from exc
    if not levels or min(levels) < 1:
        raise typer.BadParameter("levels must be positive integers")
    return levels


def _formats(value: str) -> list[str]:
    fmts = [f.strip().lower() for f in value.split(",") if f.strip()]
    bad = set(fmts) - {"md", "html"}
    if bad:
        raise typer.BadParameter(f"unknown format(s): {', '.join(sorted(bad))}")
    return fmts


@app.command()
def run(
    model: Annotated[str, typer.Option("--model", "-m", help="Model name sent in the request.")],
    base_url: Annotated[
        str,
        typer.Option("--base-url", "-u", envvar="OPENAI_BASE_URL", help="API base URL incl. /v1."),
    ] = "http://localhost:8000/v1",
    concurrency: Annotated[
        str, typer.Option("--concurrency", "-c", help="Comma-separated concurrency sweep.")
    ] = "1,4,16",
    requests: Annotated[
        int | None,
        typer.Option("--requests", "-n", min=1, help="Requests per level [default: 64 if no -d]."),
    ] = None,
    duration: Annotated[
        float | None, typer.Option("--duration", "-d", min=0.1, help="Seconds per level.")
    ] = None,
    api: Annotated[str, typer.Option(help="'chat' (/chat/completions) or 'completions'.")] = "chat",
    dataset: Annotated[
        Path | None,
        typer.Option(exists=True, dir_okay=False, help="JSONL prompts (prompt|text|messages)."),
    ] = None,
    input_tokens: Annotated[
        int, typer.Option(min=1, help="Target prompt length for synthetic prompts.")
    ] = 256,
    max_tokens: Annotated[int, typer.Option(min=1, help="max_tokens per request.")] = 128,
    stream: Annotated[bool, typer.Option(help="Use SSE streaming (needed for TTFT/ITL).")] = True,
    stream_usage: Annotated[
        bool, typer.Option(help="Send stream_options.include_usage for exact token counts.")
    ] = True,
    ignore_eos: Annotated[
        bool, typer.Option(help="vLLM: always generate max_tokens (stable output length).")
    ] = False,
    temperature: Annotated[float, typer.Option(help="Sampling temperature.")] = 0.0,
    api_key: Annotated[
        str | None,
        typer.Option(envvar="OPENAI_API_KEY", show_default=False, help="Bearer token."),
    ] = None,
    timeout: Annotated[float, typer.Option(help="Per-request timeout in seconds.")] = 300.0,
    warmup: Annotated[int, typer.Option(min=0, help="Unmeasured warm-up requests.")] = 0,
    slo_ttft_ms: Annotated[
        float | None, typer.Option(help="Goodput SLO on TTFT (ms). Pass 0 to disable.")
    ] = 500.0,
    slo_tpot_ms: Annotated[float | None, typer.Option(help="Goodput SLO on TPOT (ms).")] = None,
    slo_e2e_ms: Annotated[float | None, typer.Option(help="Goodput SLO on E2E (ms).")] = None,
    gpu_cost_per_hour: Annotated[
        float | None, typer.Option(help="GPU $/hour → adds $/1M output tokens.")
    ] = None,
    out: Annotated[Path, typer.Option("--out", "-o", help="Output directory.")] = Path("results"),
    report: Annotated[str, typer.Option(help="Report formats: md,html (comma list).")] = "md,html",
    raw: Annotated[bool, typer.Option(help="Include per-request records in results.json.")] = False,
    seed: Annotated[int, typer.Option(help="Seed for synthetic prompts.")] = 0,
) -> None:
    """Run a concurrency sweep and write results.json + reports."""
    levels = _ints(concurrency)
    formats = _formats(report)
    if api not in ("chat", "completions"):
        raise typer.BadParameter("must be 'chat' or 'completions'", param_hint="--api")
    if requests is None and duration is None:
        requests = 64
    cfg = RunConfig(
        base_url=base_url,
        model=model,
        concurrency=levels,
        requests=requests,
        duration_s=duration,
        api=api,
        max_tokens=max_tokens,
        stream=stream,
        stream_usage=stream_usage,
        ignore_eos=ignore_eos,
        temperature=temperature,
        timeout_s=timeout,
        warmup=warmup,
        api_key=api_key,
        slo=SLO(ttft_ms=slo_ttft_ms or None, tpot_ms=slo_tpot_ms, e2e_ms=slo_e2e_ms),
        gpu_cost_per_hour=gpu_cost_per_hour,
    )
    if dataset:
        prompts = load_jsonl(dataset)
    else:
        n = (requests or 0) * len(levels) + warmup if requests else 4096
        prompts = synthetic_prompts(max(n, 1), input_tokens, seed=seed)

    console.print(
        f"[bold]llm-loadtest {__version__}[/bold] → {base_url} · model [cyan]{model}[/cyan] · "
        f"{len(prompts)} prompts · levels {levels}"
    )
    with Progress(
        TextColumn("[bold]c={task.fields[c]:>4}"),
        BarColumn(),
        MofNCompleteColumn(),
        TextColumn("errors: {task.fields[errors]}"),
        TimeElapsedColumn(),
        console=console,
        transient=True,
    ) as progress:
        state: dict[str, int] = {}

        def on_start(c: int) -> None:
            state["task"] = progress.add_task("", total=requests, c=c, errors=0)
            state["errors"] = 0

        def on_result(r) -> None:
            if not r.ok:
                state["errors"] += 1
            progress.update(state["task"], advance=1, errors=state["errors"])

        def on_end(s: dict) -> None:
            progress.remove_task(state["task"])
            console.print(
                f"  c={s['concurrency']:<4} {s['successful']}/{s['requests']} ok · "
                f"{s['output_token_throughput']:.1f} tok/s · "
                f"TTFT p50 {s['ttft_ms']['p50'] or 0:.0f} ms"
            )

        results = asyncio.run(
            run_sweep(
                cfg, prompts, on_level_start=on_start, on_result=on_result, on_level_end=on_end
            )
        )
    if not raw:
        results.pop("raw", None)
    render_console(results, console)
    for path in write_reports(results, out, formats):
        console.print(f"[dim]wrote {path}[/dim]")
    if all(lv["successful"] == 0 for lv in results["levels"]):
        console.print("[bold red]All requests failed.[/bold red]")
        raise typer.Exit(1)


@app.command("report")
def report_cmd(
    results_json: Annotated[Path, typer.Argument(exists=True, dir_okay=False)],
    out: Annotated[Path | None, typer.Option("--out", "-o", help="Default: next to JSON.")] = None,
    report: Annotated[str, typer.Option(help="Report formats: md,html.")] = "md,html",
) -> None:
    """Re-render the console table and reports from an existing results.json."""
    results = json.loads(results_json.read_text(encoding="utf-8"))
    render_console(results, console)
    for path in write_reports(
        results, out or results_json.parent, _formats(report), write_json=False
    ):
        console.print(f"[dim]wrote {path}[/dim]")


@app.command("fake-server")
def fake_server(
    host: Annotated[str, typer.Option(help="Bind address.")] = "127.0.0.1",
    port: Annotated[int, typer.Option(help="Port.")] = 8000,
    ttft_ms: Annotated[float, typer.Option(help="Base time to first token.")] = 80.0,
    itl_ms: Annotated[float, typer.Option(help="Base inter-token latency.")] = 15.0,
    slowdown: Annotated[
        float, typer.Option(help="Extra latency per concurrent request (0.02 = +2%).")
    ] = 0.02,
    error_rate: Annotated[float, typer.Option(min=0, max=1, help="Fraction of HTTP 500s.")] = 0.0,
) -> None:
    """Serve a fake OpenAI-compatible streaming endpoint (no GPU) for demos and CI."""
    try:
        import uvicorn
    except ImportError:
        console.print("[red]uvicorn is required: pip install 'llm-loadtest[fake]'[/red]")
        raise typer.Exit(1) from None
    from .fake_server import FakeOpenAIServer

    server = FakeOpenAIServer(
        ttft_ms=ttft_ms, itl_ms=itl_ms, slowdown=slowdown, error_rate=error_rate
    )
    console.print(f"fake OpenAI-compatible server on http://{host}:{port}/v1")
    uvicorn.run(server, host=host, port=port, log_level="warning")
