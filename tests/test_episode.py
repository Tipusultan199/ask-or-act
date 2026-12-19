"""The agent loop with the MockLLM test double (no GPU). These check behaviour, not results."""

import hashlib

import pytest

from ask_or_act.actions import pick_place
from ask_or_act.episode import EpisodeConfig, _teacher, run_calibration_episode, run_episode
from ask_or_act.llm.mock import MockLLM
from ask_or_act.planner import Planner, StepOptions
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


class Spy(MockLLM):
    """The test double, keeping every prompt it is shown."""

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.prompts = []

    def chat(self, messages, **kw):
        self.prompts.append(messages[-1]["content"])
        return super().chat(messages, **kw)


def test_dialogue_stays_out_of_the_planner_history_unless_asked_for():
    task, spec = first("ambiguous"), PolicySpec("always")
    for on in (False, True):
        llm = Spy(seed=0, noise=0.0)
        r = run_episode(task, SymbolicWorld(), Planner(llm), spec, make_policy(spec), seed=3,
                        cfg=EpisodeConfig(dialogue_in_history=on))
        assert r["n_questions"] >= 2 and r["success"]
        assert any("The robot asked" in p for p in llm.prompts) == on


def test_an_object_moved_back_is_reported_in_test_and_calibration_unless_switched_off():
    task, spec = next(t for t in SUITE if t.template.endswith("+displace")), PolicySpec("never")
    for on in (True, False):
        llm = Spy(seed=0, noise=0.0)
        r = run_episode(task, SymbolicWorld(), Planner(llm), spec, make_policy(spec), seed=3,
                        cfg=EpisodeConfig(report_disturbances=on))
        assert r["success"] and r["perturbation_events"][0]["kind"] == "displace"
        assert any("observed: a person moved the" in p for p in llm.prompts) == on
        llm = Spy(seed=0, noise=0.0)
        run_calibration_episode(task, SymbolicWorld(), Planner(llm), seed=3, cfg=EpisodeConfig(report_disturbances=on))
        assert any("observed: a person moved the" in p for p in llm.prompts) == on


def test_calibration_follows_the_option_a_covered_test_episode_takes():
    a, b = pick_place("red_cube", "white_tray"), pick_place("blue_cube", "white_tray")
    c = pick_place("red_cube", "black_mat")
    so = StepOptions([a, b, c], ["A", "B", "C"], "D", {"A": 0.2, "B": 0.5, "C": 0.3, "D": 0.0}, 1.0)
    assert _teacher(so, frozenset({a, b})) == b  # the most likely correct option
    tie = StepOptions([a, b], ["A", "B"], "C", {"A": 0.5, "B": 0.5, "C": 0.0}, 1.0)
    assert _teacher(tie, frozenset({a, b})) == a  # on a tie the earlier letter, as the user picks
    assert _teacher(so, frozenset({pick_place("green_cube", "black_mat")})) == pick_place("green_cube", "black_mat")


class PromptSeeded(MockLLM):
    """The test double with its randomness set by the prompt text, as a real model's answer depends on its
    whole prompt: the same prompt always gets the same answer, and a changed prompt may get another."""

    def chat(self, messages, **kw):
        self.reseed(int(hashlib.sha256(messages[-1]["content"].encode()).hexdigest()[:8], 16))
        return super().chat(messages, **kw)


def _coverage_mismatches(dialogue: bool, q: float = 0.85, n: int = 40) -> tuple[int, int]:
    spec, bad, covered = PolicySpec("conformal", 0.1), 0, 0
    for task in SUITE[:n]:
        cal = run_calibration_episode(task, SymbolicWorld(), Planner(PromptSeeded(noise=2.0)), seed=5)
        r = run_episode(task, SymbolicWorld(), Planner(PromptSeeded(noise=2.0)), spec, make_policy(spec, {0.1: q}),
                        seed=5, cfg=EpisodeConfig(dialogue_in_history=dialogue))
        bad += r["covered"] != (cal["score"] <= q + 1e-9)
        covered += r["covered"]
    return bad, covered


def test_test_coverage_matches_the_calibration_score():
    """A test episode is covered at q_hat exactly when its calibration score is at most q_hat, because
    calibration and test see the same prompts until the first step that is not covered. With the
    dialogue in the planner's history the prompts differ and the two disagree (the bug this guards)."""
    bad, covered = _coverage_mismatches(dialogue=False)
    assert bad == 0 and 0 < covered < 40
    assert _coverage_mismatches(dialogue=True)[0] > 0
