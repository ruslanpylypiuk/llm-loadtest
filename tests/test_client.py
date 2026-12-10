import asyncio
import json

import httpx
import pytest

from llm_loadtest.client import build_request, send_request
from llm_loadtest.dataset import Prompt
from llm_loadtest.fake_server import FakeOpenAIServer

from .conftest import asgi_client

PROMPT = Prompt(text="hello world")


def _send(app, **kw):
    async def go():
        async with asgi_client(app) as client:
            return await send_request(client, PROMPT, model="fake", **kw)

    return asyncio.run(go())


@pytest.mark.parametrize("api", ["chat", "completions"])
def test_streaming_counts_tokens_and_itl(api):
    r = _send(FakeOpenAIServer(ttft_ms=0, itl_ms=0), api=api, max_tokens=12)
    assert r.ok and r.error is None and r.status == 200
    assert r.output_tokens == 12
    assert len(r.itls) == 11  # role-only first chunk must not count as a token
    assert r.input_tokens is not None
    assert 0 <= r.ttft <= r.e2e


def test_streaming_without_usage_falls_back_to_chunk_count():
    r = _send(FakeOpenAIServer(ttft_ms=0, itl_ms=0), max_tokens=7, stream_usage=False)
    assert r.ok and r.output_tokens == 7 and r.input_tokens is None


def test_non_streaming_uses_usage_and_sets_ttft_to_e2e():
    r = _send(FakeOpenAIServer(ttft_ms=0, itl_ms=0), max_tokens=5, stream=False)
    assert r.ok and r.output_tokens == 5 and r.itls == []
    assert r.ttft == r.e2e


def test_http_error_is_recorded_not_raised():
    r = _send(FakeOpenAIServer(error_rate=1.0))
    assert not r.ok and r.status == 500
    assert r.error.startswith("HTTP 500") and "injected failure" in r.error


def test_connection_error_is_recorded():
    async def go():
        def refuse(request):
            raise httpx.ConnectError("refused", request=request)

        transport = httpx.MockTransport(refuse)
        async with httpx.AsyncClient(transport=transport, base_url="http://x/v1") as client:
            return await send_request(client, PROMPT, model="m")

    r = asyncio.run(go())
    assert not r.ok and r.error.startswith("ConnectError")


def test_clock_injection_gives_exact_ttft_and_itl():
    """Drive the parser with a fake clock to check the timing arithmetic exactly."""
    ticks = iter([10.0, 10.25, 10.30, 10.40, 10.45])  # start, tok1, tok2, tok3, end
    chunks = [{"choices": [{"index": 0, "delta": {"content": f"t{i} "}}]} for i in range(3)]
    sse = "".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n"

    async def go():
        transport = httpx.MockTransport(
            lambda req: httpx.Response(200, text=sse, headers={"content-type": "text/event-stream"})
        )
        async with httpx.AsyncClient(transport=transport, base_url="http://x/v1") as client:
            return await send_request(client, PROMPT, model="m", clock=lambda: next(ticks))

    r = asyncio.run(go())
    assert r.ok and r.output_tokens == 3
    assert r.ttft == pytest.approx(0.25)
    assert r.itls == pytest.approx([0.05, 0.10])
    assert r.e2e == pytest.approx(0.45)
    assert r.tpot == pytest.approx(0.10)


def test_build_request_bodies():
    path, body = build_request(PROMPT, model="m", max_tokens=9, ignore_eos=True)
    assert path == "chat/completions"
    assert body["messages"] == [{"role": "user", "content": "hello world"}]
    assert body["stream"] and body["stream_options"] == {"include_usage": True}
    assert body["max_tokens"] == 9 and body["ignore_eos"] is True
    path, body = build_request(
        Prompt(text="x", max_tokens=3), model="m", api="completions", stream=False
    )
    assert path == "completions" and body["prompt"] == "x" and body["max_tokens"] == 3
    assert "stream" not in body
    with pytest.raises(ValueError):
        build_request(PROMPT, model="m", api="embeddings")


def test_real_socket_streaming_timings(live_server):
    """Against a real HTTP server: TTFT ≈ 40 ms, ITL ≈ 5 ms."""

    async def go():
        async with httpx.AsyncClient(base_url=live_server) as client:
            return await send_request(client, PROMPT, model="fake", max_tokens=10)

    r = asyncio.run(go())
    assert r.ok and r.output_tokens == 10
    assert 0.035 <= r.ttft < 1.0
    assert r.e2e >= r.ttft + 9 * 0.004
    assert all(g >= 0.003 for g in r.itls)
