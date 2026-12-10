# llm-loadtest

[![CI](https://github.com/ruslanpylypiuk/llm-loadtest/actions/workflows/ci.yml/badge.svg)](https://github.com/ruslanpylypiuk/llm-loadtest/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)

**Load-test any OpenAI-compatible LLM endpoint** (vLLM, TGI, Ollama, OpenAI, LiteLLM and other
gateways) across a concurrency sweep. It measures **TTFT, inter-token latency, end-to-end latency,
throughput and goodput against an SLO**, and can estimate **$ per 1M tokens** from your GPU's
hourly price. Results come out as a console table, `results.json`, and a self-contained
Markdown/HTML report.

![HTML report](docs/report.png)

## Why

"How many users can this GPU serve?" is the question behind most LLM capacity planning, and
average latency doesn't answer it. Users notice **time to first token** and **streaming
smoothness**, and as concurrency goes up throughput rises while tail latency gets worse.
`llm-loadtest` sweeps concurrency and reports **goodput**: requests per second that still met
your latency SLO. That tells you the concurrency to run at and what each token costs there.

- **Small and readable.** About 1.2k lines of Python (`asyncio` + `httpx` + `typer` + `rich`).
  It doesn't need a tokenizer, a model download or a GPU.
- **Works with any server that speaks `/v1/chat/completions` or `/v1/completions`**, streaming or not.
- **Built-in fake server** (`llm-loadtest fake-server`) for demos, CI and testing your own
  dashboards without a GPU.
- **Reproducible**: seeded synthetic prompts with a target input length. Each prompt gets a
  unique prefix so prefix caching can't inflate the numbers.

## Install

```bash
pip install "git+https://github.com/ruslanpylypiuk/llm-loadtest"        # CLI
pip install "llm-loadtest[fake] @ git+https://github.com/ruslanpylypiuk/llm-loadtest"  # + fake server
# or, from a clone:
uv sync && uv run llm-loadtest --help
# or Docker:
docker build -t llm-loadtest . && docker run --rm --network host llm-loadtest run --help
```

## Quick start (no GPU needed)

```bash
llm-loadtest fake-server --port 8765 --ttft-ms 60 --itl-ms 12 --slowdown 0.03 &
llm-loadtest run -u http://127.0.0.1:8765/v1 -m demo-model \
  -c 1,4,16,64 -n 64 --max-tokens 64 --slo-ttft-ms 120 --gpu-cost-per-hour 2.5
```

This is real output from that command:

```
                                         llm-loadtest · demo-model · chat · stream · max_tokens=64
┏━━━━━━━┳━━━━━━━━━━┳━━━━━━━┳━━━━━━━━━━━┳━━━━━━━━━━┳━━━━━━━━━━┳━━━━━━━━━┳━━━━━━━━━┳━━━━━━━━━┳━━━━━━━━━┳━━━━━━━━━┳━━━━━━━━━┳━━━━━━━━━━━━━━┓
┃ Conc. ┃ OK/Total ┃ Req/s ┃ Out tok/s ┃ TTFT p50 ┃ TTFT p99 ┃ ITL p50 ┃ ITL p99 ┃ E2E p50 ┃ E2E p99 ┃ Goodput ┃ SLO met ┃ $/1M out tok ┃
┡━━━━━━━╇━━━━━━━━━━╇━━━━━━━╇━━━━━━━━━━━╇━━━━━━━━━━╇━━━━━━━━━━╇━━━━━━━━━╇━━━━━━━━━╇━━━━━━━━━╇━━━━━━━━━╇━━━━━━━━━╇━━━━━━━━━╇━━━━━━━━━━━━━━┩
│     1 │    64/64 │  1.13 │      72.4 │       64 │       73 │    13.1 │    13.5 │     883 │     895 │    1.13 │    100% │        $9.59 │
│     4 │    64/64 │  4.17 │     266.9 │       67 │       69 │    14.2 │    15.0 │     957 │     979 │    4.17 │    100% │        $2.60 │
│    16 │    64/64 │ 12.91 │     826.2 │       87 │       93 │    18.1 │    19.7 │   1,235 │   1,250 │   12.91 │    100% │        $0.84 │
│    64 │    64/64 │ 26.05 │   1,667.4 │      141 │      190 │    35.1 │    80.9 │   2,419 │   2,440 │    7.73 │     30% │        $0.42 │
└───────┴──────────┴───────┴───────────┴──────────┴──────────┴─────────┴─────────┴─────────┴─────────┴─────────┴─────────┴──────────────┘
                                          latencies in ms · goodput in req/s · SLO: TTFT ≤ 120 ms
Best goodput: 12.91 req/s at concurrency 16 (826 output tok/s, SLO: TTFT ≤ 120 ms).
wrote results/results.json
wrote results/report.md
wrote results/report.html
```

At c=64, raw throughput doubles, but only 30% of requests meet the TTFT SLO, so goodput falls.
Under this SLO, **c=16 is the right operating point**.

## Usage against real servers

```bash
# vLLM (`vllm serve meta-llama/Llama-3.1-8B-Instruct`), fixed output length via ignore_eos
llm-loadtest run -u http://localhost:8000/v1 -m meta-llama/Llama-3.1-8B-Instruct \
  -c 1,8,32,128 -n 200 --input-tokens 1024 --max-tokens 256 --ignore-eos \
  --slo-ttft-ms 500 --slo-tpot-ms 50 --gpu-cost-per-hour 2.49 --warmup 4

# Ollama (OpenAI-compatible API on :11434)
llm-loadtest run -u http://localhost:11434/v1 -m llama3.2:3b -c 1,2,4 -n 20 --max-tokens 128

# TGI: use --no-stream-usage if your version rejects `stream_options`
llm-loadtest run -u http://localhost:8080/v1 -m tgi -c 1,4,16 -d 60 --no-stream-usage

# OpenAI / any gateway (key read from $OPENAI_API_KEY)
llm-loadtest run -u https://api.openai.com/v1 -m gpt-4o-mini -c 1,4 -n 20 --dataset examples/prompts.jsonl

# Time-boxed levels instead of a request count; legacy completions API; no streaming
llm-loadtest run -m my-model -c 4,16 -d 120 --api completions --no-stream

# Re-render reports from a previous run
llm-loadtest report results/results.json --report md,html
```

Key options (`llm-loadtest run --help` lists all of them):

| Option | Default | Meaning |
|---|---|---|
| `-u, --base-url` | `http://localhost:8000/v1` (or `$OPENAI_BASE_URL`) | API base URL including `/v1` |
| `-m, --model` | required | Model name sent in the request |
| `-c, --concurrency` | `1,4,16` | Concurrency levels to sweep (closed-loop workers) |
| `-n, --requests` / `-d, --duration` | `64` / – | Budget per level: request count and/or seconds |
| `--input-tokens` | `256` | Target prompt length for synthetic prompts |
| `--dataset` | – | JSONL file: `"text"`, `{"prompt": ...}` or `{"messages": [...]}`, optional `max_tokens` |
| `--max-tokens` | `128` | Output cap per request (`--ignore-eos` forces it on vLLM) |
| `--stream/--no-stream` | stream | SSE streaming (required for real TTFT/ITL) |
| `--slo-ttft-ms` / `--slo-tpot-ms` / `--slo-e2e-ms` | `500` / – / – | Goodput SLO (all thresholds that are set must hold) |
| `--gpu-cost-per-hour` | – | Adds a $/1M output tokens column |
| `-o, --out` / `--report` / `--raw` | `results` / `md,html` / off | Output dir, report formats, per-request records in JSON |

The CLI exits with code **1** when every request failed, so you can use it as a smoke check in CI.

## Metric definitions

| Metric | Definition |
|---|---|
| **TTFT** | Time to first token: from sending the request to the first SSE chunk with non-empty content. Role-only chunks don't count. Reasoning tokens (`reasoning_content`) do. |
| **ITL** | Inter-token latency: gap between consecutive content chunks. Percentiles are taken over *all gaps* of all requests in the level. |
| **TPOT** | Time per output token: `(E2E − TTFT) / (output_tokens − 1)` per request. |
| **E2E** | End-to-end latency: from sending the request to the end of the response. |
| **Output tokens** | `usage.completion_tokens` from the server (requested via `stream_options.include_usage`). Falls back to the number of content chunks. |
| **Req/s, Out tok/s** | Successful requests, and their output tokens, divided by the level's wall-clock time (first send → last response). |
| **Goodput** | Requests per second that **succeeded and met every SLO threshold**. *SLO met* = good / total requests. |
| **$/1M out tok** | `gpu_$_per_hour / 3600 / output_tok_per_s × 1e6`. This is the cost if the hardware runs at that load around the clock. |
| **Percentiles** | Linear interpolation (NumPy default). Latencies are in ms. |

Notes: with `--no-stream`, TTFT equals E2E, because the first token arrives with the last one,
and ITL isn't available. In `--duration` mode, requests that are still running at the deadline
are allowed to finish and are counted.

## How it works

```
src/llm_loadtest/
├── cli.py          # typer CLI: run / report / fake-server
├── runner.py       # concurrency sweep: N closed-loop asyncio workers per level
├── client.py       # one timed request; SSE parsing; TTFT/ITL/E2E capture
├── metrics.py      # percentiles, throughput, goodput vs SLO, cost per 1M tokens
├── dataset.py      # synthetic prompts (target token length) and JSONL loader
├── report.py       # rich console table, Markdown, self-contained HTML + SVG charts
└── fake_server.py  # dependency-free ASGI OpenAI-compatible streaming mock
```

Tests (`uv run pytest`) cover:

- metric math on hand-computed fixtures
- an injected clock for exact TTFT/ITL arithmetic
- the full sweep against the in-process fake server (`httpx.ASGITransport`)
- real-socket streaming timings against a live uvicorn server
- the CLI end to end

## Development

```bash
uv sync
uv run pytest -q
uv run ruff check . && uv run ruff format --check .
```

## Roadmap

- [ ] Open-loop mode: Poisson arrivals at a target request rate, alongside closed-loop concurrency
- [ ] Tokenizer-accurate prompt lengths (optional `tiktoken` / HF tokenizer)
- [ ] Input/output length distributions (e.g. ShareGPT-style datasets)
- [ ] Prometheus scrape of server-side metrics (KV-cache usage, queue depth) during the run
- [ ] Compare mode: diff two `results.json` files (e.g. before/after a config change)
- [ ] Embeddings and multimodal request types

## License

[MIT](LICENSE) © 2026 Ruslan Pylypiuk
