"""Asking policies: given the scored options of one step, act or ask.

* never        - always act on the most likely option (no help)
* always       - always ask the user to choose among the options
* threshold@t  - act when the top option has probability >= t, otherwise ask (uncalibrated)
* conformal@e  - act when the conformal prediction set at level 1-e holds one action (KnowNo)
* self         - the model itself decides whether to ask (free-form; handled in episode.py)
* open_loop    - plan everything up front and never look again (handled in episode.py)
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

from .actions import Action
from .conformal import prediction_set
from .planner import StepOptions

KINDS = ("never", "always", "threshold", "conformal", "self", "open_loop")


@dataclass(frozen=True)
class PolicySpec:
    kind: str
    param: float | None = None

    @property
    def tag(self) -> str:
        return self.kind if self.param is None else f"{self.kind}@{self.param:g}"


def parse_policy_specs(items) -> list[PolicySpec]:
    """Accepts "never", "conformal@0.1", {"conformal": [0.1, 0.2]} or {"threshold": 0.7}."""
    specs: list[PolicySpec] = []
    for item in items:
        if isinstance(item, str):
            kind, _, param = item.partition("@")
            specs.append(PolicySpec(kind, float(param) if param else None))
        elif isinstance(item, dict):
            for kind, params in item.items():
                for p in params if isinstance(params, list) else [params]:
                    specs.append(PolicySpec(kind, float(p)))
        else:
            raise ValueError(f"bad policy entry {item!r}")
    for s in specs:
        if s.kind not in KINDS:
            raise ValueError(f"unknown policy {s.kind!r}")
        if s.kind in ("threshold", "conformal") and s.param is None:
            raise ValueError(f"{s.kind} needs a parameter, e.g. {s.kind}@0.1")
    return specs


@dataclass
class Decision:
    act: Action | None  # execute this now, or None to ask
    ask: list[Action]  # options to offer when asking (empty list = open question)
    pred_set: list[str]  # letters in the prediction set (set-based policies)
    reason: str


class Policy(ABC):
    set_based = False

    def __init__(self, spec: PolicySpec):
        self.spec = spec

    @abstractmethod
    def decide(self, so: StepOptions) -> Decision: ...

    @staticmethod
    def _ranked(so: StepOptions) -> list[Action]:
        return [so.action_of(k) for k in sorted(so.letters, key=lambda k: -so.probs.get(k, 0.0))]


class NeverAsk(Policy):
    def decide(self, so):
        best = so.best()
        if best is None:
            return Decision(None, [], [], "no valid option was proposed")
        return Decision(best[1], [], [best[0]], "never asks")


class AlwaysAsk(Policy):
    set_based = True

    def decide(self, so):
        return Decision(None, self._ranked(so), [*so.letters, so.other], "always asks")


class ThresholdAsk(Policy):
    def decide(self, so):
        best = so.best()
        if best is not None and so.probs.get(best[0], 0.0) >= self.spec.param:
            return Decision(best[1], [], [best[0]], "top option above threshold")
        return Decision(None, self._ranked(so), [], "top option below threshold")


class ConformalAsk(Policy):
    set_based = True

    def __init__(self, spec: PolicySpec, qhat: float):
        super().__init__(spec)
        self.qhat = qhat

    def decide(self, so):
        pred = prediction_set(so.probs, self.qhat)
        concrete = [so.action_of(k) for k in pred if k != so.other]
        if len(pred) == 1 and concrete:
            return Decision(concrete[0], [], pred, "prediction set has one action")
        if concrete:
            return Decision(None, concrete, pred, "prediction set has several options")
        return Decision(None, [], pred, "the right action may not be among the options")


def make_policy(spec: PolicySpec, qhat: dict[float, float] | None = None) -> Policy | None:
    """Policy object for set/score-based kinds; None for 'self' and 'open_loop' (episode-level modes)."""
    if spec.kind == "never":
        return NeverAsk(spec)
    if spec.kind == "always":
        return AlwaysAsk(spec)
    if spec.kind == "threshold":
        return ThresholdAsk(spec)
    if spec.kind == "conformal":
        if not qhat or spec.param not in qhat:
            raise ValueError(f"no calibrated q_hat for epsilon={spec.param}; run calibration first")
        return ConformalAsk(spec, qhat[spec.param])
    return None
