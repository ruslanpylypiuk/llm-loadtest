import asyncio
import json

import httpx
import pytest

from llm_loadtest.dataset import load_jsonl, synthetic_prompts
from llm_loadtest.fake_server import FakeOpenAIServer
from llm_loadtest.metrics import SLO
from llm_loadtest.report import best_level, render_html, render_markdown, write_reports
from llm_loadtest.runner import RunConfig, run_sweep


def _sweep(app, **cfg_kw):
    cfg = RunConfig(base_url="http://fake/v1", model="fake", **cfg_kw)
    prompts = synthetic_prompts(64, input_tokens=32)
    return asyncio.run(run_sweep(cfg, prompts, transport=httpx.ASGITransport(app=app)))


def test_sweep_runs_every_level_with_request_budget():
    app = FakeOpenAIServer(ttft_ms=1, itl_ms=0)
    res = _sweep(app, concurrency=[1, 2, 4], requests=10, max_tokens=8, warmup=2)
    assert [lv["concurrency"] for lv in res["levels"]] == [1, 2, 4]
    for lv in res["levels"]:
        assert lv["requests"] == lv["successful"] == 10
        assert lv["total_output_tokens"] == 80
        assert lv["request_throughput"] > 0
    assert app.served == 2 + 30  # warm-up + 3 levels
    assert "api_key" not in res["config"]
    json.dumps(res)  # fully serialisable


def test_sweep_duration_mode_stops_on_time():
    res = _sweep(
        FakeOpenAIServer(ttft_ms=5, itl_ms=1),
        concurrency=[2],
        requests=None,
        duration_s=0.3,
        max_tokens=4,
    )
    lv = res["levels"][0]
    assert lv["requests"] >= 2
    assert 0.25 <= lv["duration_s"] < 1.5


def test_sweep_concurrency_is_actually_concurrent():
    """With 100 ms per request, 8 requests at c=8 take ~0.1 s, at c=1 ~0.8 s."""
    res = _sweep(
        FakeOpenAIServer(ttft_ms=100, itl_ms=0, slowdown=0),
        concurrency=[1, 8],
        requests=8,
        max_tokens=1,
    )
    c1, c8 = res["levels"]
    assert c1["duration_s"] >= 0.75
    assert c8["duration_s"] < 0.4
    assert c8["request_throughput"] > 3 * c1["request_throughput"]


def test_errors_and_goodput():
    res = _sweep(FakeOpenAIServer(error_rate=1.0), concurrency=[2], requests=4)
    lv = res["levels"][0]
    assert lv["failed"] == 4 and lv["goodput"] == 0
    assert next(iter(lv["errors"])).startswith("HTTP 500")
    assert best_level(res) is None


def test_reports_render(tmp_path):
    res = _sweep(
        FakeOpenAIServer(ttft_ms=1, itl_ms=0),
        concurrency=[1, 2],
        requests=4,
        max_tokens=4,
        slo=SLO(ttft_ms=1000),
        gpu_cost_per_hour=2.5,
    )
    md = render_markdown(res)
    assert "| Concurrency |" in md and "$/1M out tok" in md and "Best goodput" in md
    html = render_html(res)
    assert html.startswith("<!doctype html>") and html.count("<svg") == 4
    paths = write_reports(res, tmp_path, ["md", "html"])
    assert sorted(p.name for p in paths) == ["report.html", "report.md", "results.json"]
    assert json.loads((tmp_path / "results.json").read_text())["levels"][1]["concurrency"] == 2


def test_run_config_validation():
    with pytest.raises(ValueError):
        RunConfig(base_url="x", model="m", concurrency=[0])
    with pytest.raises(ValueError):
        RunConfig(base_url="x", model="m", requests=None, duration_s=None)


def test_synthetic_prompts_hit_target_length():
    prompts = synthetic_prompts(5, input_tokens=400, seed=1)
    assert len({p.text for p in prompts}) == 5
    words = len(prompts[0].text.split())
    assert abs(words / 0.75 - 400) < 400 * 0.05
    assert synthetic_prompts(2, 50, seed=3)[1].text == synthetic_prompts(2, 50, seed=3)[1].text


def test_load_jsonl(tmp_path):
    f = tmp_path / "p.jsonl"
    f.write_text(
        '# comment\n"plain string"\n{"prompt": "p", "max_tokens": 5}\n'
        '{"messages": [{"role": "user", "content": "hi"}]}\n\n'
    )
    ps = load_jsonl(f)
    assert [p.completion_text() for p in ps] == ["plain string", "p", "hi"]
    assert ps[1].max_tokens == 5 and ps[2].chat_messages()[0]["content"] == "hi"
    (tmp_path / "bad.jsonl").write_text('{"foo": 1}\n')
    with pytest.raises(ValueError):
        load_jsonl(tmp_path / "bad.jsonl")
