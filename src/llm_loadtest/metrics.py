"""Aggregation: percentiles, throughput, goodput vs SLO, cost per 1M tokens."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from statistics import fmean
from typing import Any

from .client import RequestResult


def percentile(values: Sequence[float], q: float) -> float | None:
    """Percentile with linear interpolation (same as numpy's default)."""
    if not values:
        return None
    s = sorted(values)
    k = (len(s) - 1) * q / 100.0
    lo, hi = math.floor(k), math.ceil(k)
    return float(s[lo] + (s[hi] - s[lo]) * (k - lo))


def distribution(values_s: Iterable[float | None], scale: float = 1000.0) -> dict[str, Any]:
    """mean/p50/p90/p99 of ``values_s`` (seconds), scaled (default: to ms)."""
    vals = [v * scale for v in values_s if v is not None]
    if not vals:
        return {"mean": None, "p50": None, "p90": None, "p99": None}
    return {
        "mean": fmean(vals),
        "p50": percentile(vals, 50),
        "p90": percentile(vals, 90),
        "p99": percentile(vals, 99),
    }


@dataclass
class SLO:
    """A request is 'good' if it succeeded and meets every threshold that is set."""

    ttft_ms: float | None = 500.0
    tpot_ms: float | None = None
    e2e_ms: float | None = None

    def is_met(self, r: RequestResult) -> bool:
        if not r.ok:
            return False
        if self.ttft_ms is not None and (r.ttft is None or r.ttft * 1000 > self.ttft_ms):
            return False
        tpot = r.tpot
        if self.tpot_ms is not None and tpot is not None and tpot * 1000 > self.tpot_ms:
            return False
        return not (self.e2e_ms is not None and r.e2e * 1000 > self.e2e_ms)

    def describe(self) -> str:
        parts = [
            f"{name} ≤ {value:g} ms"
            for name, value in (
                ("TTFT", self.ttft_ms),
                ("TPOT", self.tpot_ms),
                ("E2E", self.e2e_ms),
            )
            if value is not None
        ]
        return " and ".join(parts) or "none"


def cost_per_million(gpu_cost_per_hour: float | None, tokens_per_s: float) -> float | None:
    """$ per 1M tokens if the GPU(s) ran at this throughput for an hour."""
    if not gpu_cost_per_hour or tokens_per_s <= 0:
        return None
    return gpu_cost_per_hour / 3600.0 / tokens_per_s * 1_000_000


def summarize(
    results: Sequence[RequestResult],
    concurrency: int,
    wall_s: float,
    slo: SLO,
    gpu_cost_per_hour: float | None = None,
) -> dict[str, Any]:
    """Aggregate one concurrency level. Latencies are reported in milliseconds."""
    ok = [r for r in results if r.ok]
    wall = max(wall_s, 1e-9)
    out_tokens = sum(r.output_tokens for r in ok)
    in_tokens = sum(r.input_tokens or 0 for r in ok)
    good = sum(1 for r in results if slo.is_met(r))
    out_tps = out_tokens / wall
    errors = Counter(r.error or "unknown" for r in results if not r.ok)
    return {
        "concurrency": concurrency,
        "requests": len(results),
        "successful": len(ok),
        "failed": len(results) - len(ok),
        "duration_s": wall_s,
        "request_throughput": len(ok) / wall,
        "output_token_throughput": out_tps,
        "input_token_throughput": in_tokens / wall,
        "total_output_tokens": out_tokens,
        "mean_output_tokens": fmean([r.output_tokens for r in ok]) if ok else 0.0,
        "goodput": good / wall,
        "slo_attainment": good / len(results) if results else 0.0,
        "ttft_ms": distribution(r.ttft for r in ok),
        "itl_ms": distribution(g for r in ok for g in r.itls),
        "tpot_ms": distribution(r.tpot for r in ok),
        "e2e_ms": distribution(r.e2e for r in ok),
        "cost_per_1m_output_tokens": cost_per_million(gpu_cost_per_hour, out_tps),
        "errors": dict(errors.most_common(5)),
    }
