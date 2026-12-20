"""Response cache: identical repeatable requests are answered once.

A request is repeatable when it is greedy (temperature 0) or sampled with a fixed seed. The step-1
prompt of a task is the same for every asking policy, so caching cuts the number of model calls
and makes reruns reproducible. Each worker process writes its own JSONL file.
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

    def preload(self, path: str) -> int:
        """Add the replies in another cache file (a finished run's, say) without writing to that file, so
        an episode of that run can be replayed exactly. Returns the number of replies read."""
        n = 0
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                try:
                    row = json.loads(line)
                    self._mem.setdefault(row["key"], row["reply"])
                    n += 1
                except (json.JSONDecodeError, KeyError):
                    continue
        return n

    def _key(self, messages, max_tokens, logprobs, temperature=0.0, think=False, seed=None) -> str:
        req = {"model": self.inner.name, "messages": messages, "max_tokens": max_tokens, "logprobs": logprobs}
        if temperature > 0 or think or seed is not None:  # older cache files hold greedy replies under the short key
            req.update({"temperature": temperature, "think": bool(think), "seed": seed})
        payload = json.dumps(req, sort_keys=True)
        return hashlib.sha256(payload.encode()).hexdigest()

    def chat(self, messages, *, max_tokens=256, temperature=0.0, logprobs=0, tag="", think=False,
             seed=None) -> LLMReply:
        kw = {"max_tokens": max_tokens, "temperature": temperature, "logprobs": logprobs, "tag": tag,
              "think": think, "seed": seed}
        if temperature > 0 and seed is None:  # unrepeatable sampling is never cached
            return self.inner.chat(messages, **kw)
        key = self._key(messages, max_tokens, logprobs, temperature, think, seed)
        if key in self._mem:
            reply = LLMReply(**self._mem[key])
            reply.cached = True
            reply.seconds = 0.0
            return reply
        reply = self.inner.chat(messages, **kw)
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
