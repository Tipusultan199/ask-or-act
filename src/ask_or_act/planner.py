"""The language-model planner.

Each step follows the KnowNo recipe (Ren et al., CoRL 2023):
1. *propose*: the model lists up to k candidate next actions;
2. *score*: the model is shown the candidates as lettered options (plus "an action not listed
   here") and the probability of each letter is read from the first-token log-probabilities, or,
   for backends without log-probabilities, asked for as JSON.
An asking policy then decides from those scores whether to act or to ask.

Two options matter for instruction-tuned models, whose first-token probabilities are close to 0 or 1:
* ``think``: the calls that write actions (propose, act, plan) may use the model's reasoning mode.
* ``perm_k``: score the same candidates ``perm_k`` times, with the options rotated (and, with
  ``permute_scene``, the scene's lists shuffled), and average. A choice that follows the listing
  order instead of the instruction then shows up as spread-out probability.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import random
import re
from dataclasses import asdict, dataclass, field

from .actions import Action, parse_action
from .llm.base import LLMClient, LLMReply
from .prompts import SYSTEM, act_prompt, choose_prompt, plan_prompt, probs_prompt, propose_prompt, shuffle_scene

LETTERS = "ABCDEFGH"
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
    truncated: int = 0  # answers cut off at the token limit (not the one-token scoring calls)
    think_retries: int = 0  # reasoning replies with no usable answer, asked again without reasoning

    def add(self, r: LLMReply, answer: bool = True) -> None:
        """Count one call; ``answer`` is False for a scoring call, which always stops at its one token."""
        self.calls += 1
        self.prompt_tokens += r.prompt_tokens
        self.completion_tokens += r.completion_tokens
        self.seconds += r.seconds
        self.cached += int(r.cached)
        self.truncated += int(answer and r.finish == "length")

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
    shows: list = field(default_factory=list)  # per presentation: [letter it picked, its probability]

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
            **({"presentations": self.shows} if self.shows else {}),
        }


# ----------------------------------------------------------------------------- parsing helpers


def strip_think(text: str) -> str:
    """The answer part of a reply: what follows the reasoning block. A reply whose reasoning was cut
    off (no closing tag) has no answer, so drafts written while reasoning are never parsed."""
    text = text or ""
    if "</think>" in text:
        return text.rsplit("</think>", 1)[1]
    if "<think>" in text:
        return text.split("<think>", 1)[0]
    return text


def extract_json(text: str):
    """The first JSON object in ``text`` (ignores <think> blocks, code fences and surrounding prose)."""
    text = strip_think(text)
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
    found = _ACTION_TEXT_RE.findall(strip_think(text))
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
                 top_logprobs: int = 20, max_tokens: int = 256, think=(), think_max_tokens: int = 3072,
                 think_temperature: float = 0.6, perm_k: int = 1, permute_scene: bool = False):
        if scoring not in ("logprob", "verbalized"):
            raise ValueError("scoring must be 'logprob' or 'verbalized'")
        unknown = set(think or ()) - {"propose", "act", "plan"}
        if unknown:
            raise ValueError(f"think can list propose, act and plan, not {sorted(unknown)}")
        self.llm = llm
        self.scoring = scoring
        self.max_options = max_options
        self.top_logprobs = top_logprobs
        self.max_tokens = max_tokens
        self.think = frozenset(think or ())
        self.think_max_tokens = think_max_tokens
        self.think_temperature = think_temperature
        self.perm_k = max(1, int(perm_k))
        self.permute_scene = bool(permute_scene)

    @staticmethod
    def _messages(user: str) -> list[dict]:
        return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]

    def _ask_llm(self, user: str, usage: Usage, tag: str, **kw) -> LLMReply:
        reply = self.llm.chat(self._messages(user), tag=tag, **kw)
        usage.add(reply, answer=kw.get("max_tokens", 2) > 1)
        return reply

    @staticmethod
    def _seed(text: str) -> int:
        return int(hashlib.sha256(text.encode()).hexdigest()[:8], 16)

    def _generate(self, user: str, usage: Usage, tag: str, parse, max_tokens: int):
        """A call that writes actions. With reasoning on for ``tag`` the reply is sampled with a seed
        fixed by the prompt, so reruns repeat. If it has no usable answer (for example the reasoning
        ran past the token limit), ask once more without reasoning. Returns (parsed or None, reply)."""
        if tag in self.think:
            reply = self._ask_llm(user, usage, tag, max_tokens=self.think_max_tokens,
                                  temperature=self.think_temperature, think=True, seed=self._seed(user))
            out = parse(reply.text)
            if out is not None:
                return out, reply
            usage.think_retries += 1
        reply = self._ask_llm(user, usage, tag, max_tokens=max_tokens)
        return parse(reply.text), reply

    def options(self, ctx: PlanContext, usage: Usage) -> StepOptions:
        raw, _ = self._generate(propose_prompt(ctx, self.max_options), usage, "propose",
                                lambda text: extract_list(text, "options"), self.max_tokens)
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
        probs, mass, shows = self._score(ctx, options, letters, other, usage)
        return StepOptions(options, letters, other, probs, mass, raw, shows)

    def _score(self, ctx, options, letters, other, usage) -> tuple[dict[str, float], float, list]:
        """Option probabilities, averaged over ``perm_k`` presentations. Presentation k rotates the
        options by k places (``other`` stays last) and, with ``permute_scene``, shuffles the scene's
        lists; presentation 0 is the plain prompt."""
        n = len(options)
        if self.perm_k == 1 or n == 0:
            probs, mass = self._score_once(ctx, options, letters, other, usage)
            return probs, mass, []
        acc = dict.fromkeys([*letters, other], 0.0)
        masses, shows = [], []
        seed = self._seed(ctx.instruction + ctx.scene_text + "\n".join(ctx.history))
        for k in range(self.perm_k):
            order = [(i + k) % n for i in range(n)]  # shown letter j holds options[order[j]]
            pctx = ctx
            if self.permute_scene and k > 0:
                pctx = dataclasses.replace(ctx, scene_text=shuffle_scene(ctx.scene_text, random.Random(seed + k)))
            p, mass = self._score_once(pctx, [options[i] for i in order], letters, other, usage)
            for j, i in enumerate(order):
                acc[letters[i]] += p.get(letters[j], 0.0) / self.perm_k
            acc[other] += p.get(other, 0.0) / self.perm_k
            masses.append(mass)
            top = max(p, key=p.get)
            shows.append([letters[order[letters.index(top)]] if top in letters else other, round(p[top], 4)])
        return acc, sum(masses) / len(masses), shows

    def _score_once(self, ctx, options, letters, other, usage) -> tuple[dict[str, float], float]:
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

        def parse(text):
            d = extract_json(text)
            if isinstance(d, dict):
                if d.get("ask"):
                    return None, str(d["ask"])
                a = parse_action(str(d.get("action", "")), ctx.object_ids, ctx.place_ids)
                if a is not None:
                    return a, None
            return None

        out, reply = self._generate(act_prompt(ctx), usage, "act", parse, self.max_tokens)
        if out is not None:
            return out
        usage.parse_failures += 1
        return parse_action(strip_think(reply.text), ctx.object_ids, ctx.place_ids), None

    def plan(self, ctx: PlanContext, usage: Usage) -> list[Action]:
        """Whole plan up front, for the open-loop baseline."""
        raw, _ = self._generate(plan_prompt(ctx), usage, "plan", lambda text: extract_list(text, "plan"),
                                2 * self.max_tokens)
        raw = raw or []
        if not raw:
            usage.parse_failures += 1
        return [a for a in (parse_action(s, ctx.object_ids, ctx.place_ids) for s in raw) if a is not None]
