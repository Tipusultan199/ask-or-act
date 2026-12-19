"""TEST DOUBLE: a fake language model that answers planner prompts from a ground-truth view.

It exists so the whole pipeline (prompts, parsing, scoring, conformal calibration, asking,
recovery, reports) can be tested on a laptop or in CI without a GPU. It only uses what a real
model could infer from the prompt (the scene, the instruction and the dialogue so far); it never
looks at the user's hidden goal. Numbers produced with it are NOT results: never report them.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass

import numpy as np

from ..actions import DONE_ACTION, INFEASIBLE_ACTION, Action, parse_action, pick_place
from ..oracle import correct_next_actions
from ..scene import Scene
from ..tasks import Goal
from .base import LLMClient, LLMReply

_OPTION_RE = re.compile(r"^([A-H])\) (.+)$", re.M)


@dataclass
class OracleView:
    scene: Scene
    zone_of: dict
    goals: list[Goal]  # goals still consistent with the dialogue and the actions taken so far
    feasible: bool


class MockLLM(LLMClient):
    name = "mock"
    supports_logprobs = True

    def __init__(self, seed: int = 0, noise: float = 0.5, distractor_weight: float = 0.05,
                 error_rate: float = 0.0, ask_rate: float = 0.7, order_weight: float = 0.15):
        self.noise = noise
        self.distractor_weight = distractor_weight
        self.order_weight = order_weight  # weight of a correct step that is not the next one in the goal's order
        self.error_rate = error_rate
        self.ask_rate = ask_rate
        self.view: OracleView | None = None
        self.reseed(seed)

    def reseed(self, seed: int) -> None:
        self.rng = np.random.default_rng(seed)

    def bind(self, view: OracleView) -> None:
        self.view = view

    # ------------------------------------------------------------------ helpers

    def _candidate_weights(self) -> dict[Action, float]:
        """Correct next steps under every goal still possible. Like a model that works through an
        instruction in order, the first pending step of a goal gets weight 1 and later ones less."""
        v = self.view
        if not v.feasible or not v.goals:
            return {INFEASIBLE_ACTION: 1.0}
        w: dict[Action, float] = {}
        for g in v.goals:
            pending = [pick_place(o, z) for o, z in g.placements if v.zone_of.get(o) != z]
            for i, a in enumerate(pending or [DONE_ACTION]):
                w[a] = max(w.get(a, 0.0), 1.0 if i == 0 else self.order_weight)
        return w

    def _ambiguous(self) -> bool:
        return sum(w >= 1.0 for w in self._candidate_weights().values()) > 1

    def _distractor(self, exclude: list[Action]) -> Action | None:
        v = self.view
        pool = [
            pick_place(o, z)
            for o in v.scene.object_ids
            for z in v.scene.zone_ids
            if pick_place(o, z) not in exclude and v.zone_of.get(o) != z
        ]
        return pool[int(self.rng.integers(len(pool)))] if pool else None

    def _weights(self, prompt: str) -> dict[str, float]:
        listed = _OPTION_RE.findall(prompt)
        cands = self._candidate_weights()
        names = (self.view.scene.object_ids, self.view.scene.zone_ids)
        weights: dict[str, float] = {}
        other = None
        for letter, text in listed:
            if "not listed" in text:
                other = letter
                continue
            a = parse_action(text, *names)
            weights[letter] = cands.get(a, self.distractor_weight)
        if other is not None:
            weights[other] = 0.02 if any(w >= 1.0 for w in weights.values()) else 1.0
        for k in weights:
            weights[k] *= math.exp(self.noise * float(self.rng.standard_normal()))
        wrong = [k for k, w in weights.items() if k != other and w < 0.5]
        if wrong and self.rng.random() < self.error_rate:  # simulated model mistake
            weights[wrong[int(self.rng.integers(len(wrong)))]] = 2.0 * max(weights.values())
        total = sum(weights.values()) or 1.0
        return {k: w / total for k, w in weights.items()}

    # ------------------------------------------------------------------ chat

    def chat(self, messages, *, max_tokens=256, temperature=0.0, logprobs=0, tag="", think=False,
             seed=None) -> LLMReply:
        if self.view is None:
            raise RuntimeError("MockLLM.bind() must be called before each planner step")
        prompt = messages[-1]["content"]
        if tag == "propose":
            w = self._candidate_weights()
            cands = sorted(w)
            shuffled = [cands[int(i)] for i in self.rng.permutation(len(cands))]
            order = sorted(shuffled, key=lambda a: -w[a])[:3]  # most likely first, ties in random order
            extra = self._distractor(order)
            opts = order + ([extra] if extra else [])
            return LLMReply(json.dumps({"options": [str(a) for a in opts]}), prompt_tokens=len(prompt) // 4)
        if tag in ("choose", "probs"):
            probs = self._weights(prompt)
            if tag == "probs":
                return LLMReply(json.dumps({k: round(p, 4) for k, p in probs.items()}))
            best = max(probs, key=probs.get) if probs else "A"
            top = {k: math.log(max(p, 1e-12)) for k, p in probs.items()} if logprobs else None
            return LLMReply(best, top_logprobs=top, prompt_tokens=len(prompt) // 4, completion_tokens=1)
        if tag == "act":
            if self._ambiguous() and self.rng.random() < self.ask_rate:
                return LLMReply(json.dumps({"ask": "Which one do you mean?"}))
            w = self._candidate_weights()
            top = sorted(a for a, x in w.items() if x >= 1.0) or sorted(w)
            a = top[int(self.rng.integers(len(top)))]
            cands = sorted(w)
            if self.rng.random() < self.error_rate:
                a = self._distractor(cands) or a
            return LLMReply(json.dumps({"action": str(a)}))
        if tag == "plan":
            v = self.view
            if not v.feasible or not v.goals:
                return LLMReply(json.dumps({"plan": ["report_infeasible()"]}))
            g = v.goals[int(self.rng.integers(len(v.goals)))]
            steps = [str(a) for a in sorted(correct_next_actions(v.zone_of, g)) if a.kind == "pick_place"]
            return LLMReply(json.dumps({"plan": steps + ["done()"]}))
        return LLMReply("")


def find_mock(llm: LLMClient) -> MockLLM | None:
    """The MockLLM inside ``llm`` (possibly wrapped by a cache), or None for real backends."""
    while llm is not None:
        if isinstance(llm, MockLLM):
            return llm
        llm = getattr(llm, "inner", None)
    return None
