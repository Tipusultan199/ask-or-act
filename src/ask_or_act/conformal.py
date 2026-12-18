"""Split conformal prediction for multi-step planning (the KnowNo construction).

Calibration: for each calibration task, follow a correct plan and record, at every step, one
minus the model's probability of the best *correct* option. The task's score is the largest of
these (the worst step). With n calibration scores, q_hat is their ceil((n+1)(1-eps))/n quantile.

Test time: at every step the prediction set is every option whose probability is at least
1 - q_hat. The robot acts when the set holds exactly one action and asks otherwise. If test tasks
are exchangeable with calibration tasks, the set contains a correct option at every step of a
task with probability at least 1 - eps (Ren et al., 2023, Theorem 2).
"""

from __future__ import annotations

import math


def step_score(probs: dict[str, float], true_letters: list[str]) -> float:
    """Nonconformity of one step: 1 - max probability over the correct letters."""
    if not true_letters:
        return 1.0
    return 1.0 - max(probs.get(k, 0.0) for k in true_letters)


def conformal_quantile(scores: list[float], epsilon: float) -> float:
    """The ceil((n+1)(1-eps))/n empirical quantile. Returns 1.0 (always ask) when n is too small."""
    if not 0.0 < epsilon < 1.0:
        raise ValueError("epsilon must be in (0, 1)")
    n = len(scores)
    if n == 0:
        return 1.0
    k = math.ceil((n + 1) * (1.0 - epsilon))
    if k > n:
        return 1.0
    return float(sorted(scores)[k - 1])


def prediction_set(probs: dict[str, float], qhat: float, tol: float = 1e-9) -> list[str]:
    """Letters whose probability is at least 1 - q_hat, most likely first."""
    keep = [k for k, p in probs.items() if 1.0 - p <= qhat + tol]
    return sorted(keep, key=lambda k: -probs[k])


def empirical_coverage(scores: list[float], qhat: float) -> float:
    """Fraction of tasks whose worst step would have been covered at q_hat."""
    if not scores:
        return float("nan")
    return sum(s <= qhat + 1e-9 for s in scores) / len(scores)
