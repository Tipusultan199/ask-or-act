"""A simulated user who knows the real goal and answers the robot's questions."""

from __future__ import annotations

from collections.abc import Mapping

from .actions import DONE, INFEASIBLE_ACTION, Action, describe_action
from .oracle import correct_next_actions
from .tasks import Task

LETTERS = "ABCDEFGH"


class SimulatedUser:
    """Answers multiple-choice questions by picking the option that matches the hidden goal,
    and open questions with one short instruction for the next step."""

    def __init__(self, task: Task):
        self.task = task
        self.last_hint: Action | None = None

    def answer_choice(self, options: list[Action], zone_of: Mapping[str, str | None]) -> tuple[int | None, str]:
        correct = correct_next_actions(zone_of, self.task.goal)
        for i, a in enumerate(options):
            if a in correct:
                self.last_hint = a
                return i, f"{LETTERS[i]}."
        return None, "None of those. " + self.answer_open(zone_of)

    def answer_open(self, zone_of: Mapping[str, str | None]) -> str:
        if not self.task.feasible:
            self.last_hint = INFEASIBLE_ACTION
            return f"Oh, sorry: {self.task.note}, so it can't be done."
        a = min(correct_next_actions(zone_of, self.task.goal))
        self.last_hint = a
        if a.kind == DONE:
            return "That's everything, thank you."
        return f"Please {describe_action(a, self.task.scene)}."
