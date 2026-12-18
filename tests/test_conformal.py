import numpy as np
import pytest

from ask_or_act.conformal import conformal_quantile, empirical_coverage, prediction_set, step_score


def test_quantile_rank():
    scores = [0.1 * i for i in range(1, 11)]  # 0.1 .. 1.0, n = 10
    # ceil(11 * 0.8) = 9 -> 9th smallest
    assert conformal_quantile(scores, 0.2) == pytest.approx(0.9)
    # ceil(11 * 0.95) = 11 > 10 -> cannot certify: always ask
    assert conformal_quantile(scores, 0.05) == 1.0
    assert conformal_quantile([], 0.1) == 1.0
    with pytest.raises(ValueError):
        conformal_quantile(scores, 0.0)


def test_step_score_and_set():
    probs = {"A": 0.7, "B": 0.25, "C": 0.05}
    assert step_score(probs, ["B"]) == pytest.approx(0.75)
    assert step_score(probs, ["A", "B"]) == pytest.approx(0.3)
    assert step_score(probs, []) == 1.0
    assert prediction_set(probs, 0.3) == ["A"]
    assert prediction_set(probs, 0.8) == ["A", "B"]
    assert prediction_set(probs, 1.0) == ["A", "B", "C"]


def test_marginal_coverage_holds_on_exchangeable_data():
    rng = np.random.default_rng(0)
    eps, n_cal, n_test, trials = 0.15, 100, 400, 200
    covs = []
    for _ in range(trials):
        s = rng.beta(2, 5, size=n_cal + n_test)
        q = conformal_quantile(list(s[:n_cal]), eps)
        covs.append(empirical_coverage(list(s[n_cal:]), q))
    assert np.mean(covs) >= 1 - eps - 0.01
