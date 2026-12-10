"""Prompt sources: synthetic prompts of a target length, or a JSONL file."""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# Rough English average; good enough to hit a *target* prompt size without a tokenizer.
WORDS_PER_TOKEN = 0.75

INSTRUCTION = "Continue the following text with a long, detailed story:\n\n"

_WORDS = (
    "the quick brown fox jumps over a lazy dog near river mountain city light shadow engine "
    "model token latency throughput cluster memory kernel batch cache signal network packet "
    "garden ocean forest history science music letter window bridge story planet orbit system "
    "data value metric winter summer copper silver market harbor village library theory"
).split()


@dataclass
class Prompt:
    """One request payload. Either plain ``text`` or chat ``messages``."""

    text: str = ""
    messages: list[dict[str, Any]] | None = None
    max_tokens: int | None = None

    def chat_messages(self) -> list[dict[str, Any]]:
        return self.messages if self.messages else [{"role": "user", "content": self.text}]

    def completion_text(self) -> str:
        if self.text:
            return self.text
        return "\n".join(str(m.get("content", "")) for m in self.messages or [])


def approx_tokens(text: str) -> int:
    """Tokenizer-free token estimate (~0.75 words per token)."""
    return max(1, round(len(text.split()) / WORDS_PER_TOKEN))


def synthetic_prompts(n: int, input_tokens: int, seed: int = 0) -> list[Prompt]:
    """Generate ``n`` distinct prompts of roughly ``input_tokens`` tokens each.

    Each prompt starts with a unique id so server-side prefix caching can't make
    later requests artificially cheap.
    """
    rng = random.Random(seed)
    n_words = max(1, round(input_tokens * WORDS_PER_TOKEN) - len(INSTRUCTION.split()) - 1)
    return [
        Prompt(text=f"[{i}] {INSTRUCTION}" + " ".join(rng.choice(_WORDS) for _ in range(n_words)))
        for i in range(n)
    ]


def load_jsonl(path: str | Path) -> list[Prompt]:
    """Load prompts from JSONL.

    Each line is either a JSON string, or an object with ``prompt``/``text`` or
    ``messages`` (OpenAI chat format) and an optional per-request ``max_tokens``.
    Blank lines and lines starting with ``#`` are skipped.
    """
    prompts: list[Prompt] = []
    for lineno, raw in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        obj = json.loads(line)
        if isinstance(obj, str):
            prompts.append(Prompt(text=obj))
            continue
        max_tokens = obj.get("max_tokens")
        if obj.get("messages"):
            prompts.append(Prompt(messages=obj["messages"], max_tokens=max_tokens))
            continue
        text = obj.get("prompt") or obj.get("text")
        if not text:
            raise ValueError(f"{path}:{lineno}: expected 'prompt', 'text' or 'messages'")
        prompts.append(Prompt(text=text, max_tokens=max_tokens))
    if not prompts:
        raise ValueError(f"{path}: dataset is empty")
    return prompts
