"""A dependency-free ASGI app that mimics an OpenAI-compatible streaming server.

Used by the test-suite and by ``llm-loadtest fake-server`` for GPU-free demos.
Latency grows with the number of in-flight requests (``slowdown``) so a sweep
shows the usual throughput-vs-latency trade-off of a real batching server.
"""

from __future__ import annotations

import asyncio
import json
import random
import time
from typing import Any

from .dataset import approx_tokens

_VOCAB = "lorem ipsum dolor sit amet consectetur adipiscing elit sed do eiusmod tempor".split()


class FakeOpenAIServer:
    def __init__(
        self,
        ttft_ms: float = 80.0,
        itl_ms: float = 15.0,
        slowdown: float = 0.02,
        error_rate: float = 0.0,
        output_tokens: int | None = None,
        seed: int = 0,
        model: str = "fake-model",
    ) -> None:
        self.ttft = ttft_ms / 1000.0
        self.itl = itl_ms / 1000.0
        self.slowdown = slowdown
        self.error_rate = error_rate
        self.output_tokens = output_tokens
        self.model = model
        self.active = 0
        self.served = 0
        self._rng = random.Random(seed)

    def _factor(self) -> float:
        return 1.0 + self.slowdown * max(self.active - 1, 0)

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope["type"] == "lifespan":
            while True:
                msg = await receive()
                if msg["type"] == "lifespan.startup":
                    await send({"type": "lifespan.startup.complete"})
                elif msg["type"] == "lifespan.shutdown":
                    await send({"type": "lifespan.shutdown.complete"})
                    return
        if scope["type"] != "http":
            return
        body = b""
        while True:
            msg = await receive()
            body += msg.get("body", b"")
            if not msg.get("more_body"):
                break
        path, method = scope["path"].rstrip("/"), scope["method"]
        if method == "GET" and path.endswith("/models"):
            data = {"object": "list", "data": [{"id": self.model, "object": "model"}]}
            return await self._json(send, 200, data)
        if method == "POST" and path.endswith("/completions"):
            try:
                req = json.loads(body or b"{}")
            except ValueError:
                return await self._json(send, 400, {"error": {"message": "invalid JSON"}})
            return await self._complete(send, req, chat=path.endswith("/chat/completions"))
        return await self._json(send, 404, {"error": {"message": f"no route for {path}"}})

    async def _complete(self, send: Any, req: dict[str, Any], chat: bool) -> None:
        if self.error_rate and self._rng.random() < self.error_rate:
            return await self._json(send, 500, {"error": {"message": "injected failure"}})
        n = max(1, self.output_tokens or int(req.get("max_tokens") or 16))
        prompt = json.dumps(req.get("messages")) if chat else str(req.get("prompt", ""))
        usage = {"prompt_tokens": approx_tokens(prompt), "completion_tokens": n}
        usage["total_tokens"] = usage["prompt_tokens"] + n
        rid = f"fake-{self.served}"
        self.served += 1
        obj = "chat.completion" if chat else "text_completion"
        self.active += 1
        try:
            if not req.get("stream"):
                await asyncio.sleep((self.ttft + self.itl * (n - 1)) * self._factor())
                text = " ".join(_VOCAB[i % len(_VOCAB)] for i in range(n))
                choice = (
                    {"index": 0, "message": {"role": "assistant", "content": text}}
                    if chat
                    else {"index": 0, "text": text}
                )
                choice["finish_reason"] = "length"
                payload = {
                    "id": rid,
                    "object": obj,
                    "created": int(time.time()),
                    "model": req.get("model", self.model),
                    "choices": [choice],
                    "usage": usage,
                }
                return await self._json(send, 200, payload)

            await send(
                {
                    "type": "http.response.start",
                    "status": 200,
                    "headers": [
                        (b"content-type", b"text/event-stream"),
                        (b"cache-control", b"no-cache"),
                    ],
                }
            )
            base = {"id": rid, "object": f"{obj}.chunk", "model": req.get("model", self.model)}
            if chat:  # OpenAI sends a role-only chunk first; it must not count as a token
                role = {"index": 0, "delta": {"role": "assistant", "content": ""}}
                await self._sse(send, {**base, "choices": [role]})
            await asyncio.sleep(self.ttft * self._factor())
            for i in range(n):
                if i:
                    await asyncio.sleep(self.itl * self._factor())
                tok = _VOCAB[i % len(_VOCAB)] + " "
                choice = (
                    {"index": 0, "delta": {"content": tok}} if chat else {"index": 0, "text": tok}
                )
                choice["finish_reason"] = "length" if i == n - 1 else None
                await self._sse(send, {**base, "choices": [choice]})
            if (req.get("stream_options") or {}).get("include_usage"):
                await self._sse(send, {**base, "choices": [], "usage": usage})
            await send({"type": "http.response.body", "body": b"data: [DONE]\n\n"})
        finally:
            self.active -= 1

    @staticmethod
    async def _sse(send: Any, obj: dict[str, Any]) -> None:
        chunk = f"data: {json.dumps(obj)}\n\n".encode()
        await send({"type": "http.response.body", "body": chunk, "more_body": True})

    @staticmethod
    async def _json(send: Any, status: int, obj: dict[str, Any]) -> None:
        body = json.dumps(obj).encode()
        headers = [
            (b"content-type", b"application/json"),
            (b"content-length", str(len(body)).encode()),
        ]
        await send({"type": "http.response.start", "status": status, "headers": headers})
        await send({"type": "http.response.body", "body": body})


app = FakeOpenAIServer()  # `uvicorn llm_loadtest.fake_server:app`
