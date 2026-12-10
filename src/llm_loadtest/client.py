"""A single timed request against an OpenAI-compatible endpoint."""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from typing import Any

import httpx

from .dataset import Prompt, approx_tokens

Clock = Callable[[], float]


@dataclass
class RequestResult:
    """Timings are in seconds. ``start`` is relative to the start of its level."""

    ok: bool = False
    start: float = 0.0
    e2e: float = 0.0
    ttft: float | None = None
    output_tokens: int = 0
    input_tokens: int | None = None
    itls: list[float] = field(default_factory=list)
    status: int | None = None
    error: str | None = None

    @property
    def tpot(self) -> float | None:
        """Time per output token after the first one."""
        if not self.ok or self.ttft is None or self.output_tokens < 2:
            return None
        return max(self.e2e - self.ttft, 0.0) / (self.output_tokens - 1)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["tpot"] = self.tpot
        return d


def build_request(
    prompt: Prompt,
    *,
    model: str,
    api: str = "chat",
    max_tokens: int = 128,
    stream: bool = True,
    stream_usage: bool = True,
    ignore_eos: bool = False,
    temperature: float = 0.0,
) -> tuple[str, dict[str, Any]]:
    """Return (relative path, JSON body) for the chat or legacy completions API."""
    if api == "chat":
        path, body = "chat/completions", {"model": model, "messages": prompt.chat_messages()}
    elif api == "completions":
        path, body = "completions", {"model": model, "prompt": prompt.completion_text()}
    else:
        raise ValueError(f"unknown api {api!r} (expected 'chat' or 'completions')")
    body["max_tokens"] = prompt.max_tokens or max_tokens
    body["temperature"] = temperature
    if stream:
        body["stream"] = True
        if stream_usage:
            body["stream_options"] = {"include_usage": True}
    if ignore_eos:
        body["ignore_eos"] = True  # vLLM extension: always generate max_tokens
    return path, body


def _choice_text(obj: dict[str, Any]) -> str:
    choices = obj.get("choices") or []
    if not choices:
        return ""
    c = choices[0]
    part = c.get("delta") or c.get("message")
    if part is not None:
        reasoning = part.get("reasoning_content") or part.get("reasoning") or ""
        return (part.get("content") or "") + reasoning
    return c.get("text") or ""


async def send_request(
    client: httpx.AsyncClient,
    prompt: Prompt,
    *,
    model: str,
    api: str = "chat",
    max_tokens: int = 128,
    stream: bool = True,
    stream_usage: bool = True,
    ignore_eos: bool = False,
    temperature: float = 0.0,
    clock: Clock = time.perf_counter,
) -> RequestResult:
    """Send one request and measure TTFT / ITL / E2E. Never raises on HTTP errors."""
    path, body = build_request(
        prompt,
        model=model,
        api=api,
        max_tokens=max_tokens,
        stream=stream,
        stream_usage=stream_usage,
        ignore_eos=ignore_eos,
        temperature=temperature,
    )
    start = clock()
    res = RequestResult(start=start)
    try:
        async with client.stream("POST", path, json=body) as resp:
            res.status = resp.status_code
            if resp.status_code >= 400:
                detail = (await resp.aread()).decode(errors="replace").strip()[:160]
                res.error = f"HTTP {resp.status_code}: {detail}"
            elif stream:
                await _consume_stream(resp, res, start, clock)
            else:
                obj = json.loads(await resp.aread())
                res.e2e = clock() - start
                res.ttft = res.e2e  # without streaming the first token arrives with the last
                usage = obj.get("usage") or {}
                text = _choice_text(obj)
                res.output_tokens = usage.get("completion_tokens") or (
                    approx_tokens(text) if text else 0
                )
                res.input_tokens = usage.get("prompt_tokens")
                res.ok = res.output_tokens > 0
                if not res.ok:
                    res.error = "empty response"
    except (httpx.HTTPError, json.JSONDecodeError) as exc:
        res.error = f"{type(exc).__name__}: {exc}"[:160]
    if not res.e2e:
        res.e2e = clock() - start
    return res


async def _consume_stream(
    resp: httpx.Response, res: RequestResult, start: float, clock: Clock
) -> None:
    last: float | None = None
    chunks = 0
    usage: dict[str, Any] = {}
    async for line in resp.aiter_lines():
        if not line.startswith("data:"):
            continue  # blank separators, ": keep-alive" comments, "event:" lines
        data = line[5:].strip()
        if data == "[DONE]":
            break
        obj = json.loads(data)
        if obj.get("error"):
            res.error = f"stream error: {json.dumps(obj['error'])[:140]}"
            res.e2e = clock() - start
            return
        if obj.get("usage"):
            usage = obj["usage"]
        if _choice_text(obj):
            now = clock()
            if last is None:
                res.ttft = now - start
            else:
                res.itls.append(now - last)
            last = now
            chunks += 1
    res.e2e = clock() - start
    res.output_tokens = usage.get("completion_tokens") or chunks
    res.input_tokens = usage.get("prompt_tokens")
    res.ok = chunks > 0
    if not res.ok:
        res.error = "no tokens received"
