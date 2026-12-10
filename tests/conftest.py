from __future__ import annotations

import socket
import threading
import time
from collections.abc import Iterator

import httpx
import pytest
import uvicorn

from llm_loadtest.fake_server import FakeOpenAIServer


def asgi_client(app: FakeOpenAIServer) -> httpx.AsyncClient:
    """In-process client: no sockets, fully deterministic token content."""
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://fake/v1")


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture(scope="session")
def live_server() -> Iterator[str]:
    """A real uvicorn server on localhost so streaming timings are genuine."""
    port = _free_port()
    app = FakeOpenAIServer(ttft_ms=40, itl_ms=5, slowdown=0.0)
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.time() + 10
    while not server.started:
        if time.time() > deadline:
            raise RuntimeError("fake server did not start")
        time.sleep(0.02)
    yield f"http://127.0.0.1:{port}/v1"
    server.should_exit = True
    thread.join(timeout=5)
