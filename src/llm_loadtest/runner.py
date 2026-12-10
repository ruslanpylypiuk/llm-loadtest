"""Concurrency sweep: N closed-loop workers per level, fixed request count or duration."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from typing import Any

import httpx

from . import __version__
from .client import RequestResult, send_request
from .dataset import Prompt
from .metrics import SLO, summarize


@dataclass
class RunConfig:
    base_url: str
    model: str
    concurrency: list[int] = field(default_factory=lambda: [1])
    requests: int | None = 64
    duration_s: float | None = None
    api: str = "chat"
    max_tokens: int = 128
    stream: bool = True
    stream_usage: bool = True
    ignore_eos: bool = False
    temperature: float = 0.0
    timeout_s: float = 300.0
    warmup: int = 0
    api_key: str | None = None
    slo: SLO = field(default_factory=SLO)
    gpu_cost_per_hour: float | None = None

    def __post_init__(self) -> None:
        if not self.concurrency or min(self.concurrency) < 1:
            raise ValueError("concurrency levels must be >= 1")
        if not self.requests and not self.duration_s:
            raise ValueError("set a request count and/or a duration")

    def public_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d.pop("api_key")  # never persist secrets
        return d


def make_client(cfg: RunConfig, transport: httpx.AsyncBaseTransport | None = None):
    headers = {"User-Agent": f"llm-loadtest/{__version__}"}
    if cfg.api_key:
        headers["Authorization"] = f"Bearer {cfg.api_key}"
    n = max(cfg.concurrency)
    return httpx.AsyncClient(
        base_url=cfg.base_url,
        headers=headers,
        timeout=httpx.Timeout(cfg.timeout_s, connect=10.0),
        limits=httpx.Limits(max_connections=n, max_keepalive_connections=n),
        transport=transport,
    )


async def run_level(
    client: httpx.AsyncClient,
    cfg: RunConfig,
    prompts: Sequence[Prompt],
    concurrency: int,
    *,
    requests: int | None,
    duration_s: float | None,
    offset: int = 0,
    on_result: Callable[[RequestResult], None] | None = None,
) -> tuple[list[RequestResult], float]:
    """Run ``concurrency`` closed-loop workers until the request budget or deadline is hit."""
    results: list[RequestResult] = []
    issued = 0
    t0 = time.perf_counter()
    deadline = t0 + duration_s if duration_s else None

    def next_index() -> int | None:
        nonlocal issued
        if requests is not None and issued >= requests:
            return None
        if deadline is not None and time.perf_counter() >= deadline:
            return None
        issued += 1
        return offset + issued - 1

    async def worker() -> None:
        while (i := next_index()) is not None:
            r = await send_request(
                client,
                prompts[i % len(prompts)],
                model=cfg.model,
                api=cfg.api,
                max_tokens=cfg.max_tokens,
                stream=cfg.stream,
                stream_usage=cfg.stream_usage,
                ignore_eos=cfg.ignore_eos,
                temperature=cfg.temperature,
            )
            r.start -= t0
            results.append(r)
            if on_result:
                on_result(r)

    await asyncio.gather(*(worker() for _ in range(concurrency)))
    return results, time.perf_counter() - t0


async def run_sweep(
    cfg: RunConfig,
    prompts: Sequence[Prompt],
    *,
    transport: httpx.AsyncBaseTransport | None = None,
    on_level_start: Callable[[int], None] | None = None,
    on_result: Callable[[RequestResult], None] | None = None,
    on_level_end: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Run every concurrency level in order and return a JSON-serialisable result."""
    if not prompts:
        raise ValueError("no prompts")
    levels: list[dict[str, Any]] = []
    raw: list[dict[str, Any]] = []
    started = datetime.now(UTC)
    async with make_client(cfg, transport) as client:
        offset = 0
        if cfg.warmup:
            warm, _ = await run_level(
                client, cfg, prompts, 1, requests=cfg.warmup, duration_s=None, offset=offset
            )
            offset += len(warm)
        for c in cfg.concurrency:
            if on_level_start:
                on_level_start(c)
            results, wall = await run_level(
                client,
                cfg,
                prompts,
                c,
                requests=cfg.requests,
                duration_s=cfg.duration_s,
                offset=offset,
                on_result=on_result,
            )
            offset += len(results)
            summary = summarize(results, c, wall, cfg.slo, cfg.gpu_cost_per_hour)
            levels.append(summary)
            raw.append({"concurrency": c, "requests": [r.to_dict() for r in results]})
            if on_level_end:
                on_level_end(summary)
    return {
        "tool": "llm-loadtest",
        "version": __version__,
        "started_at": started.isoformat(timespec="seconds"),
        "config": cfg.public_dict(),
        "slo": cfg.slo.describe(),
        "levels": levels,
        "raw": raw,
    }
