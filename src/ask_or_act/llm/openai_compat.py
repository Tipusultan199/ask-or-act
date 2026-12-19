"""Client for an OpenAI-compatible chat endpoint, such as a vLLM server on a GPU node.

Start the server with, for example::

    vllm serve Qwen/Qwen3-8B --port 8000 --max-model-len 8192 --max-logprobs 20

Token log-probabilities (``logprobs`` / ``top_logprobs``) give the planner its option scores.
"""

from __future__ import annotations

import os
import time

import requests

from .base import LLMClient, LLMReply

RETRY_STATUS = {408, 429, 500, 502, 503, 504}


class OpenAICompatClient(LLMClient):
    supports_logprobs = True

    def __init__(
        self,
        model: str,
        base_url: str = "http://127.0.0.1:8000/v1",
        api_key: str | None = None,
        timeout: float = 300.0,
        max_retries: int = 6,
        extra_body: dict | None = None,
    ):
        self.model = model
        self.name = model
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY", "EMPTY")
        self.timeout = timeout
        self.max_retries = max_retries
        self.extra_body = dict(extra_body or {})
        self.session = requests.Session()

    def chat(self, messages, *, max_tokens=256, temperature=0.0, logprobs=0, tag="", think=False,
             seed=None) -> LLMReply:
        body = {"model": self.model, "messages": messages, "max_tokens": int(max_tokens), "temperature": float(temperature)}
        if logprobs:
            body["logprobs"] = True
            body["top_logprobs"] = int(logprobs)
        body.update(self.extra_body)
        # reasoning on or off for this call only (Qwen3 chat template; other templates ignore it)
        body["chat_template_kwargs"] = {**(body.get("chat_template_kwargs") or {}), "enable_thinking": bool(think)}
        if think:
            # keep the <think> tags in the text even if a tokenizer marks them special, so the answer
            # can be told apart from drafts written while reasoning (vLLM drops special tokens by default)
            body.setdefault("skip_special_tokens", False)
            if temperature > 0:  # the sampling settings Qwen3 recommends for reasoning mode
                body.setdefault("top_p", 0.95)
                body.setdefault("top_k", 20)
        if seed is not None:
            body["seed"] = int(seed)
        t0 = time.perf_counter()
        data = self._post("/chat/completions", body)
        seconds = time.perf_counter() - t0
        choice = data["choices"][0]
        text = (choice.get("message") or {}).get("content") or ""
        top = None
        if logprobs:
            content = (choice.get("logprobs") or {}).get("content") or []
            if content:
                first = content[0]
                top = {d["token"]: float(d["logprob"]) for d in (first.get("top_logprobs") or [])}
                token = first.get("token")
                if token is not None and token not in top:
                    top[token] = float(first.get("logprob", 0.0))
        usage = data.get("usage") or {}
        return LLMReply(
            text=text,
            top_logprobs=top,
            prompt_tokens=int(usage.get("prompt_tokens") or 0),
            completion_tokens=int(usage.get("completion_tokens") or 0),
            seconds=seconds,
            finish=str(choice.get("finish_reason") or ""),
        )

    def _post(self, path: str, body: dict) -> dict:
        url = self.base_url + path
        headers = {"Authorization": f"Bearer {self.api_key}"}
        delay, last = 2.0, None
        for _ in range(self.max_retries + 1):
            try:
                resp = self.session.post(url, json=body, headers=headers, timeout=self.timeout)
            except (requests.ConnectionError, requests.Timeout) as err:
                last = err
            else:
                if resp.status_code == 200:
                    return resp.json()
                if resp.status_code not in RETRY_STATUS:
                    raise RuntimeError(f"LLM server returned HTTP {resp.status_code}: {resp.text[:500]}")
                last = RuntimeError(f"HTTP {resp.status_code}: {resp.text[:200]}")
            time.sleep(delay)
            delay = min(delay * 2, 30.0)
        raise RuntimeError(f"LLM server at {self.base_url} not reachable after retries: {last}")

    def wait_until_ready(self, timeout_s: float = 1800.0, poll_s: float = 10.0) -> None:
        """Block until the server lists its models (vLLM takes a few minutes to load weights)."""
        deadline = time.time() + timeout_s
        while time.time() < deadline:
            try:
                resp = self.session.get(self.base_url + "/models", timeout=10)
                if resp.status_code == 200:
                    return
            except requests.RequestException:
                pass
            time.sleep(poll_s)
        raise TimeoutError(f"LLM server at {self.base_url} did not come up within {timeout_s:.0f} s")

    def close(self) -> None:
        self.session.close()
