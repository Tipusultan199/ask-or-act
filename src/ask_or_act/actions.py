"""The actions a planner can choose, plus helpers to parse and describe them."""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

PICK_PLACE = "pick_place"
DONE = "done"
INFEASIBLE = "report_infeasible"

_CALL_RE = re.compile(r"([A-Za-z_]+)\s*\((.*?)\)", re.S)


@dataclass(frozen=True, order=True)
class Action:
    """One planner decision. Only ``pick_place`` takes arguments."""

    kind: str
    obj: str = ""
    place: str = ""

    def __str__(self) -> str:
        if self.kind == PICK_PLACE:
            return f"{PICK_PLACE}({self.obj}, {self.place})"
        return f"{self.kind}()"


DONE_ACTION = Action(DONE)
INFEASIBLE_ACTION = Action(INFEASIBLE)


def pick_place(obj: str, place: str) -> Action:
    return Action(PICK_PLACE, obj, place)


def _norm_name(token: str) -> str:
    token = token.strip().strip("\"'`").strip()
    if "=" in token:  # keyword style, e.g. object=red_cube
        token = token.split("=", 1)[1].strip().strip("\"'`").strip()
    token = re.sub(r"^the\s+", "", token, flags=re.IGNORECASE)
    return re.sub(r"[\s\-]+", "_", token.lower())


def _match(name: str, known: Iterable[str]) -> str:
    """Resolve a slightly-off name to a known id; return '' when it is unknown or ambiguous."""
    known = list(known)
    if name in known:
        return name
    parts = set(name.split("_"))
    hits = [k for k in known if parts and parts <= set(k.split("_"))]
    return hits[0] if len(hits) == 1 else ""


def parse_action(text: str, objects: Iterable[str] | None = None, places: Iterable[str] | None = None) -> Action | None:
    """Parse ``pick_place(red_cube, white_tray)``, ``done()`` or ``report_infeasible()``.

    Returns None when the text is not an action, or when it names an object or place that is not
    in ``objects`` / ``places`` (when those are given).
    """
    if not isinstance(text, str):
        return None
    for m in _CALL_RE.finditer(text):  # the first call that is a valid action wins
        kind = m.group(1).lower()
        if kind in (DONE, INFEASIBLE):
            return Action(kind)
        args = [a for a in m.group(2).split(",") if a.strip()]
        if kind != PICK_PLACE or len(args) != 2:
            continue
        obj, place = _norm_name(args[0]), _norm_name(args[1])
        if objects is not None:
            obj = _match(obj, objects)
        if places is not None:
            place = _match(place, places)
        if obj and place:
            return Action(PICK_PLACE, obj, place)
        return None  # a pick_place with unknown names: do not guess further
    return None


def describe_action(action: Action, scene=None) -> str:
    """Plain-language version of an action, used in questions to the user."""
    if action.kind == DONE:
        return "stop, because the task is finished"
    if action.kind == INFEASIBLE:
        return "stop, because the task cannot be done here"
    if scene is not None:
        try:
            return f"put the {scene.object(action.obj).display} on the {scene.zone(action.place).display}"
        except KeyError:
            pass
    return f"put the {action.obj.replace('_', ' ')} on the {action.place.replace('_', ' ')}"
