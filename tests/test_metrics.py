import math

import pytest

from llm_loadtest.client import RequestResult
from llm_loadtest.metrics import SLO, cost_per_million, distribution, percentile, summarize


def test_percentile_linear_interpolation():
    assert percentile([], 50) is None
    assert percentile([7.0], 99) == 7.0
    assert percentile([1, 2, 3, 4], 50) == 2.5
    assert percentile([4, 1, 3, 2], 90) == pytest.approx(3.7)
    assert percentile(list(range(101)), 99) == pytest.approx(99.0)
    assert percentile([1, 2, 3, 4], 0) == 1 and percentile([1, 2, 3, 4], 100) == 4


def test_distribution_scales_to_ms_and_skips_none():
    d = distribution([0.1, None, 0.3])
    assert d["mean"] == pytest.approx(200.0)
    assert d["p50"] == pytest.approx(200.0)
    assert distribution([])["p99"] is None


def test_tpot():
    r = RequestResult(ok=True, e2e=1.0, ttft=0.2, output_tokens=9)
    assert r.tpot == pytest.approx(0.1)
    assert RequestResult(ok=True, e2e=1.0, ttft=0.2, output_tokens=1).tpot is None
    assert RequestResult(ok=False, e2e=1.0, ttft=0.2, output_tokens=9).tpot is None


def _results():
    fast = RequestResult(
        ok=True, e2e=1.0, ttft=0.2, output_tokens=9, input_tokens=100, itls=[0.1] * 8
    )
    slow = RequestResult(
        ok=True, e2e=2.0, ttft=0.6, output_tokens=11, input_tokens=100, itls=[0.14] * 10
    )
    failed = RequestResult(ok=False, e2e=0.05, error="HTTP 500: boom")
    return [fast, slow, failed]


def test_summarize_throughput_goodput_and_cost():
    s = summarize(
        _results(), concurrency=2, wall_s=2.0, slo=SLO(ttft_ms=500), gpu_cost_per_hour=2.0
    )
    assert (s["requests"], s["successful"], s["failed"]) == (3, 2, 1)
    assert s["request_throughput"] == pytest.approx(1.0)  # 2 ok / 2 s
    assert s["output_token_throughput"] == pytest.approx(10.0)  # 20 tokens / 2 s
    assert s["input_token_throughput"] == pytest.approx(100.0)
    assert s["goodput"] == pytest.approx(0.5)  # only `fast` meets TTFT<=500ms
    assert s["slo_attainment"] == pytest.approx(1 / 3)
    assert s["ttft_ms"]["p50"] == pytest.approx(400.0)
    assert s["tpot_ms"]["mean"] == pytest.approx((100 + 140) / 2)
    assert s["itl_ms"]["p50"] == pytest.approx(140.0)  # 8×100ms + 10×140ms
    assert s["cost_per_1m_output_tokens"] == pytest.approx(2.0 / 3600 / 10 * 1e6)
    assert s["errors"] == {"HTTP 500: boom": 1}


def test_slo_combinations():
    fast, slow, failed = _results()
    assert SLO(ttft_ms=None).is_met(slow)
    assert not SLO(ttft_ms=None).is_met(failed)
    assert SLO(ttft_ms=None, tpot_ms=120).is_met(fast)
    assert not SLO(ttft_ms=None, tpot_ms=120).is_met(slow)
    assert not SLO(ttft_ms=None, e2e_ms=1500).is_met(slow)
    assert SLO(ttft_ms=500, tpot_ms=50).describe() == "TTFT ≤ 500 ms and TPOT ≤ 50 ms"
    assert SLO(ttft_ms=None).describe() == "none"


def test_cost_per_million():
    assert cost_per_million(None, 100) is None
    assert cost_per_million(3.6, 0) is None
    assert math.isclose(cost_per_million(3.6, 1000), 1.0)  # $3.6/h at 1000 tok/s = $1 / 1M
