"""Response cache: identical greedy requests are answered once.

The step-1 prompt of a task is the same for every asking policy, so caching cuts the number of
model calls and makes reruns reproducible. Each worker process writes its own JSONL file.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import asdict

from .base import LLMClient, LLMReply


class CachedLLM(LLMClient):
    def __init__(self, inner: LLMClient, path: str | None = None):
        self.inner = inner
        self.name = inner.name
        self.supports_logprobs = inner.supports_logprobs
        self.path = path
        self._mem: dict[str, dict] = {}
        if path and os.path.exists(path):
            with open(path, encoding="utf-8") as fh:
                for line in fh:
                    try:
                        row = json.loads(line)
                        self._mem[row["key"]] = row["reply"]
                    except (json.JSONDecodeError, KeyError):
                        continue  # a half-written last line after a crash

    def _key(self, messages, max_tokens, logprobs) -> str:
        payload = json.dumps(
            {"model": self.inner.name, "messages": messages, "max_tokens": max_tokens, "logprobs": logprobs},
            sort_keys=True,
        )
        return hashlib.sha256(payload.encode()).hexdigest()

    def chat(self, messages, *, max_tokens=256, temperature=0.0, logprobs=0, tag="") -> LLMReply:
        if temperature > 0:
            return self.inner.chat(messages, max_tokens=max_tokens, temperature=temperature, logprobs=logprobs, tag=tag)
        key = self._key(messages, max_tokens, logprobs)
        if key in self._mem:
            reply = LLMReply(**self._mem[key])
            reply.cached = True
            reply.seconds = 0.0
            return reply
        reply = self.inner.chat(messages, max_tokens=max_tokens, temperature=0.0, logprobs=logprobs, tag=tag)
        row = asdict(reply)
        row.pop("cached", None)
        self._mem[key] = row
        if self.path:
            os.makedirs(os.path.dirname(os.path.abspath(self.path)), exist_ok=True)
            with open(self.path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps({"key": key, "reply": row}) + "\n")
        return reply

    def close(self) -> None:
        self.inner.close()
