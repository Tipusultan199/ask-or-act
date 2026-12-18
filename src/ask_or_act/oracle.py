"""Ground truth for a task: which next actions are correct, and whether the goal is reached.

Used for evaluation, for calibration labels and by the simulated user. The planner never sees it.
"""

from __future__ import annotations

from collections.abc import Mapping

from .actions import DONE_ACTION, INFEASIBLE_ACTION, PICK_PLACE, Action, pick_place
from .tasks import Goal, Task


def correct_next_actions(zone_of: Mapping[str, str | None], goal: Goal | None) -> frozenset[Action]:
    """Every action that lies on a shortest path to ``goal`` from the current placements."""
    if goal is None:
        return frozenset({INFEASIBLE_ACTION})
    todo = [pick_place(o, z) for o, z in goal.placements if zone_of.get(o) != z]
    if not todo:
        return frozenset({DONE_ACTION})
    return frozenset(todo)


def goal_satisfied(zone_of: Mapping[str, str | None], goal: Goal | None) -> bool:
    """Every goal object is on its place, and every other object is on no place."""
    if goal is None:
        return False
    target = goal.target()
    if any(o not in zone_of for o in target):
        return False
    return all(target.get(obj) == zone for obj, zone in zone_of.items())


def is_wrong_action(action: Action, task: Task) -> bool:
    """A pick_place that the user's real goal does not ask for."""
    if action.kind != PICK_PLACE:
        return False
    if task.goal is None:
        return True
    return task.goal.target().get(action.obj) != action.place


def step_is_ambiguous(task: Task, goal_ids: list[int], zone_of: Mapping[str, str | None]) -> bool:
    """True when the goals still possible disagree about what to do next."""
    if not task.feasible or len(goal_ids) < 2:
        return False
    return len({correct_next_actions(zone_of, task.goals[g]) for g in goal_ids}) > 1


def filter_goals(task: Task, goal_ids: list[int], action: Action, zone_of: Mapping[str, str | None]) -> list[int]:
    """Goals under which ``action`` was a correct move from ``zone_of``. Keeps the input if none match."""
    kept = [g for g in goal_ids if action in correct_next_actions(zone_of, task.goals[g])]
    return kept or goal_ids
