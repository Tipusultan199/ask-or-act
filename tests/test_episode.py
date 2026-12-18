"""The agent loop with the MockLLM test double (no GPU). These check behaviour, not results."""

import pytest

from ask_or_act.episode import EpisodeConfig, run_calibration_episode, run_episode
from ask_or_act.llm.mock import MockLLM
from ask_or_act.planner import Planner
from ask_or_act.policies import PolicySpec, make_policy
from ask_or_act.tasks import build_suite
from ask_or_act.world import SymbolicWorld

MIX = {"multi": 0.3, "ambiguous": 0.3, "perturbed": 0.25, "infeasible": 0.15}
SUITE = build_suite("test", 60, MIX, seed=1)


def run(task, kind, param=None, qhat=None, noise=0.0, failure=0.0, events=None):
    llm = MockLLM(seed=0, noise=noise)
    spec = PolicySpec(kind, param)
    pol = make_policy(spec, qhat)
    return run_episode(task, SymbolicWorld(grasp_failure_rate=failure), Planner(llm), spec, pol, seed=3,
                       cfg=EpisodeConfig(), on_event=events)


def first(family, template=None):
    return next(t for t in SUITE if t.family == family and (template is None or t.template.startswith(template)))


def test_record_fields():
    r = run(first("multi"), "never")
    for key in ("task_id", "family", "policy", "success", "terminated", "n_questions", "n_unneeded_questions",
                "n_wrong_actions", "n_skill_failures", "covered", "usage", "steps", "seconds"):
        assert key in r
    assert r["policy"] == "never" and r["covered"] is None


@pytest.mark.parametrize("family", ["multi", "perturbed"])
def test_noiseless_planner_finishes_unambiguous_tasks(family):
    for task in [t for t in SUITE if t.family == family][:5]:
        r = run(task, "never")
        assert r["success"], (task.instruction, r["terminated"], [s.get("action") for s in r["steps"]])
        assert r["n_questions"] == 0


def test_closed_loop_recovers_from_grasp_failures():
    task = first("multi", "sort")
    r = run(task, "never", failure=0.3)
    assert r["success"]
    assert r["n_actions"] >= task.n_steps


def test_perturbations_are_applied_and_fixed():
    task = first("perturbed")
    r = run(task, "never")
    assert r["perturbation_events"] and r["success"]


def test_ambiguity_never_guesses_conformal_asks():
    tasks = [t for t in SUITE if t.family == "ambiguous"][:8]
    never = [run(t, "never") for t in tasks]
    conf = [run(t, "conformal", 0.1, {0.1: 0.6}) for t in tasks]
    assert sum(r["success"] for r in conf) == len(tasks)
    assert all(r["n_questions"] >= 1 for r in conf)
    assert sum(r["success"] for r in never) < len(tasks)  # guessing goes wrong sometimes


def test_infeasible_tasks_end_with_report():
    task = first("infeasible")
    r = run(task, "never")
    assert r["terminated"] == "infeasible" and r["success"]


def test_self_and_open_loop_modes_run():
    task = first("ambiguous")
    r = run(task, "self")
    assert r["policy"] == "self" and r["terminated"] in ("done", "infeasible", "max_steps", "stuck")
    r = run(first("perturbed"), "open_loop")
    assert r["steps"][0]["plan"]


def test_events_are_reported():
    seen = []
    run(first("ambiguous"), "always", events=lambda kind, data: seen.append(kind))
    assert seen[0] == "start" and seen[-1] == "end" and "question" in seen and "action" in seen


def test_calibration_scores():
    task = first("multi", "two_step")
    r = run_calibration_episode(task, SymbolicWorld(), Planner(MockLLM(seed=0, noise=0.0)), seed=1)
    assert 0.0 <= r["score"] <= 1.0
    assert r["score"] == pytest.approx(max(r["step_scores"]), abs=1e-6)
    assert len(r["step_scores"]) == task.n_steps + 1  # every pick_place plus the final done()
