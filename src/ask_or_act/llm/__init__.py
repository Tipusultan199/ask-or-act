"""Language-model backends: an OpenAI-compatible server (vLLM), in-process transformers, and a test double."""

from __future__ import annotations

import os

from .base import LLMClient, LLMReply
from .cache import CachedLLM
from .mock import MockLLM, OracleView, find_mock

__all__ = ["LLMClient", "LLMReply", "CachedLLM", "MockLLM", "OracleView", "find_mock", "make_llm"]


def make_llm(cfg: dict, worker_id: int = 0, out_dir: str | None = None) -> LLMClient:
    """Build the backend named in ``cfg["llm"]["backend"]``: mock, vllm (alias openai) or hf."""
    lcfg = cfg.get("llm", {})
    backend = lcfg.get("backend", "mock")
    if backend == "mock":
        m = lcfg.get("mock", {})
        return MockLLM(seed=cfg.get("seed", 0) + 1000 * worker_id, **m)
    if backend in ("vllm", "openai"):
        from .openai_compat import OpenAICompatClient

        client: LLMClient = OpenAICompatClient(
            model=lcfg["model"],
            base_url=os.environ.get("ASK_OR_ACT_LLM_URL", lcfg.get("base_url", "http://127.0.0.1:8000/v1")),
            timeout=lcfg.get("timeout", 300.0),
            extra_body=lcfg.get("extra_body"),
        )
    elif backend == "hf":
        from .hf_local import HFLocalClient

        client = HFLocalClient(model=lcfg["model"], chat_template_kwargs=lcfg.get("chat_template_kwargs"))
    else:
        raise ValueError(f"unknown llm backend {backend!r}")
    if lcfg.get("cache", True) and out_dir:
        client = CachedLLM(client, path=os.path.join(out_dir, "cache", f"llm_w{worker_id}.jsonl"))
    return client
