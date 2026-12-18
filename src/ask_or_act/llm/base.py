"""A minimal chat interface shared by every language-model backend."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass


@dataclass
class LLMReply:
    text: str
    top_logprobs: dict[str, float] | None = None  # alternatives for the FIRST generated token
    prompt_tokens: int = 0
    completion_tokens: int = 0
    seconds: float = 0.0
    cached: bool = False


class LLMClient(ABC):
    name = "llm"
    supports_logprobs = False

    @abstractmethod
    def chat(
        self,
        messages: list[dict],
        *,
        max_tokens: int = 256,
        temperature: float = 0.0,
        logprobs: int = 0,
        tag: str = "",
    ) -> LLMReply:
        """One chat completion. ``logprobs=k`` asks for the top-k alternatives of the first token.
        ``tag`` names the planner step (propose/choose/probs/act/plan); real backends ignore it."""

    def close(self) -> None:
        return None
