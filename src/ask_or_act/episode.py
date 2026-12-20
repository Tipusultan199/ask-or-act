"""One episode: observe -> propose -> score -> act or ask -> execute -> observe again.

The loop is closed: after every action the planner sees the new scene, so failed grasps and
objects moved by a person are noticed and fixed. ``open_loop`` is the exception (a baseline).
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass

from .actions import DONE, INFEASIBLE, Action, describe_action
from .human import LETTERS, SimulatedUser
from .llm.mock import OracleView, find_mock
from .oracle import correct_next_actions, filter_goals, goal_satisfied, is_wrong_action, step_is_ambiguous
from .planner import PlanContext, Planner, Usage
from .policies import Policy, PolicySpec
from .prompts import describe_scene
from .tasks import Task
from .world.base import World


@dataclass
class EpisodeConfig:
    step_factor: int = 2  # step budget = step_factor * goal steps + extra_steps
    extra_steps: int = 4
    max_consecutive_questions: int = 3
    # Off by default: the planner sees only what was done, as in calibration. With the dialogue in the
    # history, test prompts differ from calibration prompts and the coverage guarantee no longer holds.
    dialogue_in_history: bool = False
    # After a person moves a placed object back, the next line of the history says so, as a camera check
    # after each action would. Off: the planner has to notice the change in the scene list by itself.
    report_disturbances: bool = True


class _Tracker:
    """Book-keeping shared by the test and calibration loops."""

    def __init__(self, task: Task, world: World, llm, report_disturbances: bool = True):
        self.task = task
        self.world = world
        self.report_disturbances = report_disturbances
        self.goal_ids = list(range(len(task.goals)))  # goals the planner could infer from its prompt
        self.told_ids = list(self.goal_ids)  # goals still possible given everything the user has said
        self.picks = 0
        self.events: list[dict] = []
        self.mock = find_mock(llm)

    def context(self, history: list[str]) -> tuple[PlanContext, dict]:
        state = self.world.state()
        zone_of = state.zone_of()
        if self.mock is not None:
            self.mock.bind(OracleView(self.task.scene, zone_of, [self.task.goals[g] for g in self.goal_ids],
                                      self.task.feasible))
        ctx = PlanContext(self.task.instruction, describe_scene(self.task.scene, state), list(history),
                          self.task.scene.object_ids, self.task.scene.zone_ids)
        return ctx, zone_of

    def execute(self, action: Action, zone_of: dict, history: list[str]) -> dict:
        """Run a pick_place with any scheduled perturbation; log it to the history."""
        nxt = self.picks + 1
        drop = any(p.kind == "drop" and p.after == nxt for p in self.task.perturbations)
        t0 = time.perf_counter()
        result = self.world.execute(action, drop=drop)
        sim_s = time.perf_counter() - t0
        self.picks = nxt
        if drop:
            self.events.append({"pick": nxt, "kind": "drop"})
        history.append(f"{action} -> {'succeeded' if result.success else 'failed'}: {result.message}.")
        moved = None
        if result.success:
            self.goal_ids = filter_goals(self.task, self.goal_ids, action, zone_of)
            self.told_ids = filter_goals(self.task, self.told_ids, action, zone_of)
            if any(p.kind == "displace" and p.after == nxt for p in self.task.perturbations):
                moved = self.world.displace(action.obj)
                self.events.append({"pick": nxt, "kind": "displace", "what": moved})
                if self.report_disturbances:
                    history.append(f"observed: {moved}.")
        out = {"success": result.success, "message": result.message, "sim_steps": result.sim_steps,
               "sim_seconds": round(sim_s, 3), "drop": drop}
        if moved:
            out["moved"] = moved
        return out


def _true_letters(so, correct) -> list[str]:
    hits = [k for k, a in zip(so.letters, so.options) if a in correct]
    return hits or [so.other]


def _teacher(so, correct) -> Action:
    """The step a covered test episode would take, so calibration follows the same path: the most
    likely correct option (the simulated user picks the first correct option in the robot's
    most-likely-first list; on a tie the earlier letter), or, if no option is correct, the step the
    user would name."""
    hits = [k for k, a in zip(so.letters, so.options) if a in correct]
    if hits:
        return so.action_of(max(hits, key=lambda k: so.probs.get(k, 0.0)))
    return min(correct)


def _scores(rec: dict) -> dict:
    """The planner's option scores at this step, for event listeners."""
    return {k: rec.get(k) for k in ("options", "letters", "other", "probs", "pred_set")}


def _question_text(options: list[Action], scene) -> str:
    if not options:
        return "I am not sure what to do next. What would you like me to do?"
    if len(options) == 1:
        return f"Should I {describe_action(options[0], scene)}?"
    parts = [f"({LETTERS[i]}) {describe_action(a, scene)}" for i, a in enumerate(options)]
    return "I am not sure what you mean. Should I " + ", or ".join(parts) + "?"


def run_episode(task: Task, world: World, planner: Planner, spec: PolicySpec, policy: Policy | None,
                seed: int = 0, cfg: EpisodeConfig | None = None,
                on_event: Callable[[str, dict], None] | None = None) -> dict:
    """Run one test episode and return a JSON-serialisable record.

    ``on_event(kind, data)`` (optional) is told about the episode as it unfolds: "start", "plan",
    "question", "action", "result" and "end". The demo command uses it for video captions.
    """
    cfg = cfg or EpisodeConfig()
    emit = on_event or (lambda kind, data: None)
    t_start = time.perf_counter()
    emit("start", {"instruction": task.instruction})
    world.reset(task.scene, seed)
    tr = _Tracker(task, world, planner.llm, cfg.report_disturbances)
    if tr.mock is not None:
        tr.mock.reseed(seed)
    user = SimulatedUser(task)
    usage = Usage()
    history: list[str] = []
    steps: list[dict] = []
    n_q = n_unneeded = n_wrong = n_fail = n_actions = 0
    covered_all: bool | None = True if (policy is not None and policy.set_based) else None
    terminated = "max_steps"
    budget = max(1, task.n_steps) * cfg.step_factor + cfg.extra_steps
    consecutive_q = 0

    if spec.kind == "open_loop":
        ctx, _ = tr.context(history)
        plan = planner.plan(ctx, usage)
        steps.append({"t": 0, "plan": [str(a) for a in plan]})
        emit("plan", {"plan": [str(a) for a in plan]})
        for action in plan[:budget]:
            if action.kind in (DONE, INFEASIBLE):
                terminated = "done" if action.kind == DONE else "infeasible"
                break
            zone_of = world.state().zone_of()
            n_wrong += int(is_wrong_action(action, task))
            emit("action", {"action": str(action), "text": describe_action(action, task.scene)})
            res = tr.execute(action, zone_of, history)
            emit("result", res)
            n_actions += 1
            n_fail += int(not res["success"])
            steps.append({"t": len(steps), "action": str(action), "result": res})
        else:
            terminated = "plan_ended"
    else:
        for t in range(budget):
            ctx, zone_of = tr.context(history)
            correct = correct_next_actions(zone_of, task.goal)
            ambiguous = step_is_ambiguous(task, tr.told_ids, zone_of)  # a question is needed only if this is True
            rec: dict = {"t": t, "correct": sorted(map(str, correct)), "ambiguous": ambiguous}
            action: Action | None = None
            ask: list[Action] | None = None

            if spec.kind == "self":
                action, question = planner.act(ctx, usage)
                if question is not None:
                    ask = []
                    rec["model_question"] = question
                elif action is None:
                    rec["parse_failure"] = True
                    history.append("The planner's last answer could not be understood.")
                    steps.append(rec)
                    continue
            else:
                so = planner.options(ctx, usage)
                decision = policy.decide(so)
                true = _true_letters(so, correct)
                rec.update(so.to_dict())
                rec.update({"true_letters": true, "pred_set": decision.pred_set, "reason": decision.reason})
                if policy.set_based:
                    covered = bool(set(decision.pred_set) & set(true))
                    rec["covered"] = covered
                    covered_all = bool(covered_all and covered)
                if decision.act is not None:
                    action = decision.act
                else:
                    ask = decision.ask

            if ask is not None:
                n_q += 1
                consecutive_q += 1
                if task.feasible and not ambiguous:
                    n_unneeded += 1
                if consecutive_q > cfg.max_consecutive_questions:
                    rec["stuck"] = True
                    steps.append(rec)
                    terminated = "stuck"
                    break
                question = rec.get("model_question") or _question_text(ask, task.scene)
                if ask:
                    idx, reply = user.answer_choice(ask, zone_of)
                    if idx is not None:
                        action = ask[idx]
                else:
                    reply = user.answer_open(zone_of)
                if user.last_hint is not None:
                    tr.told_ids = filter_goals(task, tr.told_ids, user.last_hint, zone_of)
                    if cfg.dialogue_in_history:  # the test-double model knows only what its prompt says
                        tr.goal_ids = filter_goals(task, tr.goal_ids, user.last_hint, zone_of)
                    if action is None:  # the user said what to do next: do it
                        action = user.last_hint
                if cfg.dialogue_in_history:
                    history.append(f'The robot asked: "{question}" The user answered: "{reply}"')
                rec.update({"question": question, "answer": reply})
                emit("question", {"question": question, "answer": reply, **_scores(rec)})
                if action is None:
                    steps.append(rec)
                    continue
            else:
                consecutive_q = 0

            rec["action"] = str(action)
            emit("action", {"action": str(action), "text": describe_action(action, task.scene),
                            "asked": "question" in rec, **_scores(rec)})
            if action.kind in (DONE, INFEASIBLE):
                terminated = "done" if action.kind == DONE else "infeasible"
                history.append(f"{action}")
                steps.append(rec)
                break
            consecutive_q = 0
            wrong = is_wrong_action(action, task)
            n_wrong += int(wrong)
            res = tr.execute(action, zone_of, history)
            emit("result", res)
            n_actions += 1
            n_fail += int(not res["success"])
            rec.update({"wrong": wrong, "result": res})
            steps.append(rec)

    final = world.state().zone_of()
    if task.feasible:
        success = goal_satisfied(final, task.goal)
    else:
        success = terminated == "infeasible" and all(z is None for z in final.values())
    emit("end", {"success": bool(success), "terminated": terminated})
    return {
        "task_id": task.task_id,
        "family": task.family,
        "template": task.template,
        "policy": spec.tag,
        "seed": seed,
        "success": bool(success),
        "terminated": terminated,
        "n_goal_steps": task.n_steps,
        "n_planner_steps": len(steps),
        "n_actions": n_actions,
        "n_questions": n_q,
        "n_unneeded_questions": n_unneeded,
        "n_wrong_actions": n_wrong,
        "n_skill_failures": n_fail,
        "covered": covered_all,
        "perturbation_events": tr.events,
        "usage": usage.as_dict(),
        "seconds": round(time.perf_counter() - t_start, 3),
        "final_placements": {k: v for k, v in final.items() if v is not None},
        "steps": steps,
    }


def run_calibration_episode(task: Task, world: World, planner: Planner, seed: int = 0,
                            cfg: EpisodeConfig | None = None) -> dict:
    """Follow a correct plan (teacher forcing) and record the model's score for it at every step.

    The plan is the one a test episode follows while its prediction sets cover the truth (see
    ``_teacher``), and the history holds only what was done, so calibration and test prompts match."""
    from .conformal import step_score

    cfg = cfg or EpisodeConfig()
    world.reset(task.scene, seed)
    tr = _Tracker(task, world, planner.llm, cfg.report_disturbances)
    if tr.mock is not None:
        tr.mock.reseed(seed)
    usage = Usage()
    history: list[str] = []
    step_scores: list[float] = []
    steps: list[dict] = []
    budget = max(1, task.n_steps) * cfg.step_factor + cfg.extra_steps
    for t in range(budget):
        ctx, zone_of = tr.context(history)
        so = planner.options(ctx, usage)
        correct = correct_next_actions(zone_of, task.goal)
        true = _true_letters(so, correct)
        s = step_score(so.probs, true)
        step_scores.append(s)
        teacher = _teacher(so, correct)
        rec = {"t": t, **so.to_dict(), "true_letters": true, "score": round(s, 6), "teacher": str(teacher)}
        if teacher.kind in (DONE, INFEASIBLE):
            steps.append(rec)
            break
        rec["result"] = tr.execute(teacher, zone_of, history)
        steps.append(rec)
    return {
        "task_id": task.task_id,
        "family": task.family,
        "template": task.template,
        "seed": seed,
        "score": max(step_scores) if step_scores else 1.0,
        "step_scores": [round(s, 6) for s in step_scores],
        "perturbation_events": tr.events,
        "usage": usage.as_dict(),
        "steps": steps,
    }
