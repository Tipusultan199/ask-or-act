import pytest

from ask_or_act.actions import pick_place
from ask_or_act.planner import StepOptions
from ask_or_act.policies import PolicySpec, make_policy, parse_policy_specs

A, B = pick_place("a", "t"), pick_place("b", "t")


def so(pa, pb, po):
    return StepOptions([A, B], ["A", "B"], "C", {"A": pa, "B": pb, "C": po}, 1.0)


def test_parse_specs():
    specs = parse_policy_specs(["never", "conformal@0.1", {"threshold": [0.5, 0.9]}, {"conformal": 0.2}])
    assert [s.tag for s in specs] == ["never", "conformal@0.1", "threshold@0.5", "threshold@0.9", "conformal@0.2"]
    with pytest.raises(ValueError):
        parse_policy_specs(["sometimes"])
    with pytest.raises(ValueError):
        parse_policy_specs(["conformal"])


def test_never_and_always():
    d = make_policy(PolicySpec("never")).decide(so(0.4, 0.5, 0.1))
    assert d.act == B
    d = make_policy(PolicySpec("always")).decide(so(0.9, 0.05, 0.05))
    assert d.act is None and d.ask == [A, B]


def test_threshold():
    pol = make_policy(PolicySpec("threshold", 0.7))
    assert pol.decide(so(0.8, 0.1, 0.1)).act == A
    d = pol.decide(so(0.6, 0.3, 0.1))
    assert d.act is None and d.ask == [A, B]


def test_conformal_sets():
    pol = make_policy(PolicySpec("conformal", 0.1), {0.1: 0.5})  # keep options with p >= 0.5
    assert pol.decide(so(0.8, 0.15, 0.05)).act == A
    pol = make_policy(PolicySpec("conformal", 0.1), {0.1: 0.7})  # keep options with p >= 0.3
    d = pol.decide(so(0.5, 0.4, 0.1))
    assert d.act is None and d.ask == [A, B] and d.pred_set == ["A", "B"]
    d = pol.decide(so(0.1, 0.1, 0.8))  # only "none of these" is likely: open question
    assert d.act is None and d.ask == [] and d.pred_set == ["C"]
    with pytest.raises(ValueError):
        make_policy(PolicySpec("conformal", 0.2), {0.1: 0.5})
