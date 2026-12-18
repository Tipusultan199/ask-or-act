"""The language-model planner.

Each step follows the KnowNo recipe (Ren et al., CoRL 2023):
1. *propose*: the model lists up to k candidate next actions;
2. *score*: the model is shown the candidates as lettered options (plus "an action not listed
   here") and the probability of each letter is read from the first-token log-probabilities, or,
   for backends without log-probabilities, asked for as JSON.
An asking policy then decides from those scores whether to act or to ask.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import asdict, dataclass, field

from .actions import Action, parse_action
from .llm.base import LLMClient, LLMReply
from .prompts import SYSTEM, act_prompt, choose_prompt, plan_prompt, probs_prompt, propose_prompt

LETTERS = "ABCDEFGH"
_THINK_RE = re.compile(r"<think>.*?</think>", re.S)
_ACTION_TEXT_RE = re.compile(r"pick_place\s*\([^()]*\)|done\s*\(\s*\)|report_infeasible\s*\(\s*\)")


@dataclass
class PlanContext:
    instruction: str
    scene_text: str
    history: list[str]
    object_ids: tuple[str, ...]
    place_ids: tuple[str, ...]


@dataclass
class Usage:
    calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    seconds: float = 0.0
    cached: int = 0
    parse_failures: int = 0

    def add(self, r: LLMReply) -> None:
        self.calls += 1
        self.prompt_tokens += r.prompt_tokens
        self.completion_tokens += r.completion_tokens
        self.seconds += r.seconds
        self.cached += int(r.cached)

    def as_dict(self) -> dict:
        return asdict(self)


@dataclass
class StepOptions:
    options: list[Action]
    letters: list[str]
    other: str
    probs: dict[str, float]
    letter_mass: float
    raw: list[str] = field(default_factory=list)

    def action_of(self, letter: str) -> Action | None:
        return self.options[self.letters.index(letter)] if letter in self.letters else None

    def best(self) -> tuple[str, Action] | None:
        if not self.options:
            return None
        letter = max(self.letters, key=lambda k: self.probs.get(k, 0.0))
        return letter, self.action_of(letter)

    def to_dict(self) -> dict:
        return {
            "options": [str(a) for a in self.options],
            "letters": self.letters,
            "other": self.other,
            "probs": {k: round(v, 6) for k, v in self.probs.items()},
            "letter_mass": round(self.letter_mass, 6),
            "raw": self.raw,
        }


# ----------------------------------------------------------------------------- parsing helpers


def extract_json(text: str):
    """The first JSON object in ``text`` (ignores <think> blocks, code fences and surrounding prose)."""
    text = _THINK_RE.sub("", text or "")
    start = text.find("{")
    while start != -1:
        depth, in_str, esc = 0, False, False
        for i in range(start, len(text)):
            ch = text[i]
            if in_str:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
            elif ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    try:
                        return json.loads(text[start : i + 1])
                    except json.JSONDecodeError:
                        break
        start = text.find("{", start + 1)
    return None


def extract_list(text: str, key: str) -> list[str] | None:
    d = extract_json(text)
    if isinstance(d, dict) and isinstance(d.get(key), list):
        return [str(x) for x in d[key]]
    found = _ACTION_TEXT_RE.findall(_THINK_RE.sub("", text or ""))
    return found or None


def letter_probs(top: dict[str, float], letters: list[str]) -> tuple[dict[str, float], float]:
    """Probability of each option letter from first-token log-probabilities.

    Token variants such as " A", "A)" or "(A" count for "A". Returns the renormalised
    probabilities and the total mass that fell on valid letters (a check on prompt-following).
    """
    mass = dict.fromkeys(letters, 0.0)
    for token, lp in top.items():
        key = token.strip().strip("*().:[]").upper()
        if key in mass:
            mass[key] += math.exp(lp)
    total = sum(mass.values())
    if total <= 0:
        return {k: 1.0 / len(letters) for k in letters}, 0.0
    return {k: v / total for k, v in mass.items()}, total


def _to_float(x) -> float:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return 0.0
    return v if math.isfinite(v) and v > 0 else 0.0


# ----------------------------------------------------------------------------- planner


class Planner:
    def __init__(self, llm: LLMClient, scoring: str = "logprob", max_options: int = 4,
                 top_logprobs: int = 20, max_tokens: int = 256):
        if scoring not in ("logprob", "verbalized"):
            raise ValueError("scoring must be 'logprob' or 'verbalized'")
        self.llm = llm
        self.scoring = scoring
        self.max_options = max_options
        self.top_logprobs = top_logprobs
        self.max_tokens = max_tokens

    @staticmethod
    def _messages(user: str) -> list[dict]:
        return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]

    def _ask_llm(self, user: str, usage: Usage, tag: str, **kw) -> LLMReply:
        reply = self.llm.chat(self._messages(user), tag=tag, **kw)
        usage.add(reply)
        return reply

    def options(self, ctx: PlanContext, usage: Usage) -> StepOptions:
        reply = self._ask_llm(propose_prompt(ctx, self.max_options), usage, "propose", max_tokens=self.max_tokens)
        raw = extract_list(reply.text, "options")
        if raw is None:
            usage.parse_failures += 1
            raw = []
        options: list[Action] = []
        for s in raw:
            a = parse_action(s, ctx.object_ids, ctx.place_ids)
            if a is not None and a not in options:
                options.append(a)
        options = options[: self.max_options]
        letters = list(LETTERS[: len(options)])
        other = LETTERS[len(options)]
        probs, mass = self._score(ctx, options, letters, other, usage)
        return StepOptions(options, letters, other, probs, mass, raw)

    def _score(self, ctx, options, letters, other, usage) -> tuple[dict[str, float], float]:
        all_letters = [*letters, other]
        if self.scoring == "logprob" and self.llm.supports_logprobs:
            reply = self._ask_llm(choose_prompt(ctx, options, letters, other), usage, "choose",
                                  max_tokens=1, temperature=0.0, logprobs=self.top_logprobs)
            if reply.top_logprobs:
                return letter_probs(reply.top_logprobs, all_letters)
            usage.parse_failures += 1  # backend gave no log-probabilities: fall back to asking for them
        reply = self._ask_llm(probs_prompt(ctx, options, letters, other), usage, "probs", max_tokens=self.max_tokens)
        d = extract_json(reply.text)
        vals = {k: _to_float(d.get(k)) for k in all_letters} if isinstance(d, dict) else {}
        total = sum(vals.values())
        if total <= 0:
            usage.parse_failures += 1
            return {k: 1.0 / len(all_letters) for k in all_letters}, 0.0
        return {k: v / total for k, v in vals.items()}, 1.0

    def act(self, ctx: PlanContext, usage: Usage) -> tuple[Action | None, str | None]:
        """Free-form step for the self-ask baseline: returns (action, None) or (None, question)."""
        reply = self._ask_llm(act_prompt(ctx), usage, "act", max_tokens=self.max_tokens)
        d = extract_json(reply.text)
        if isinstance(d, dict):
            if d.get("ask"):
                return None, str(d["ask"])
            a = parse_action(str(d.get("action", "")), ctx.object_ids, ctx.place_ids)
            if a is not None:
                return a, None
        usage.parse_failures += 1
        return parse_action(_THINK_RE.sub("", reply.text or ""), ctx.object_ids, ctx.place_ids), None

    def plan(self, ctx: PlanContext, usage: Usage) -> list[Action]:
        """Whole plan up front, for the open-loop baseline."""
        reply = self._ask_llm(plan_prompt(ctx), usage, "plan", max_tokens=2 * self.max_tokens)
        raw = extract_list(reply.text, "plan") or []
        if not raw:
            usage.parse_failures += 1
        return [a for a in (parse_action(s, ctx.object_ids, ctx.place_ids) for s in raw) if a is not None]
