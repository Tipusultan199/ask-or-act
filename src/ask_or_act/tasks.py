"""The benchmark: four task families built from templated instructions over random scenes.

* multi       - unambiguous instructions that take 1-4 pick-and-place steps
* ambiguous   - the instruction fits several goals; the user has one of them in mind (hidden)
* perturbed   - multi-step tasks where a grasp slips or a person moves a finished object back
* infeasible  - the instruction names an object or place that is not in the scene

Every task is fully determined by (seed, split, family, index), so calibration and test sets are
reproducible and never overlap.
"""

from __future__ import annotations

import zlib
from dataclasses import dataclass, field

import numpy as np

from .scene import (
    OBJECT_COLORS,
    PLACE_COLORS,
    PLACE_KINDS,
    SHAPES,
    SIZES,
    LayoutError,
    ObjAttr,
    Scene,
    Workspace,
    make_scene,
)

FAMILIES = ("multi", "ambiguous", "perturbed", "infeasible")

ALL_ATTRS = [ObjAttr(s, c, z) for s in SHAPES for c in OBJECT_COLORS for z in SIZES]
ALL_PLACES = [(k, c) for k in PLACE_KINDS for c in PLACE_COLORS]


@dataclass(frozen=True)
class Goal:
    """Required final placements, as sorted (object id, place id) pairs. Every other object must stay off all places."""

    placements: tuple[tuple[str, str], ...]

    def target(self) -> dict[str, str]:
        return dict(self.placements)


def goal(*pairs: tuple[str, str]) -> Goal:
    return Goal(tuple(sorted(pairs)))


@dataclass(frozen=True)
class Perturbation:
    """``drop``: the grasp slips during the n-th pick_place call.
    ``displace``: right after the n-th successful pick_place, a person moves that object back onto the table."""

    kind: str
    after: int


@dataclass(frozen=True)
class Task:
    task_id: str
    family: str
    template: str
    instruction: str
    scene: Scene
    goals: tuple[Goal, ...]
    true_goal: int | None
    perturbations: tuple[Perturbation, ...] = field(default_factory=tuple)
    note: str = ""

    @property
    def goal(self) -> Goal | None:
        return None if self.true_goal is None else self.goals[self.true_goal]

    @property
    def feasible(self) -> bool:
        return self.true_goal is not None

    @property
    def ambiguous(self) -> bool:
        return len(self.goals) > 1

    @property
    def n_steps(self) -> int:
        return len(self.goal.placements) if self.goal else 0


# ----------------------------------------------------------------------------- sampling helpers


def _choice(rng, seq):
    return seq[int(rng.integers(len(seq)))]


def _pick(rng, seq, k: int) -> list:
    if k > len(seq):
        raise ValueError("not enough items to pick from")
    idx = rng.choice(len(seq), size=k, replace=False)
    return [seq[int(i)] for i in idx]


def _shuffle(rng, items: list) -> list:
    return [items[int(i)] for i in rng.permutation(len(items))]


def _random_objects(rng, n: int) -> list[ObjAttr]:
    return _pick(rng, ALL_ATTRS, n)


def _random_places(rng, n: int, must: list[tuple[str, str]] | None = None) -> list[tuple[str, str]]:
    must = list(must or [])
    pool = [p for p in ALL_PLACES if p not in must]
    return _shuffle(rng, must + _pick(rng, pool, n - len(must)))


def _n(rng, lo: int, hi: int) -> int:
    """Random integer in [lo, hi] inclusive."""
    return int(rng.integers(lo, hi + 1))


# ----------------------------------------------------------------------------- multi-step templates


def t_single(rng, ws):
    sc = make_scene(rng, _random_objects(rng, _n(rng, 3, 5)), _random_places(rng, _n(rng, 2, 3)), ws)
    o, z = _choice(rng, sc.objects), _choice(rng, sc.zones)
    return dict(template="single", instruction=f"Put the {o.display} on the {z.display}.", scene=sc,
                goals=(goal((o.id, z.id)),), true_goal=0)


def t_two_step(rng, ws):
    sc = make_scene(rng, _random_objects(rng, _n(rng, 3, 5)), _random_places(rng, _n(rng, 2, 3)), ws)
    o1, o2 = _pick(rng, list(sc.objects), 2)
    z1, z2 = _choice(rng, sc.zones), _choice(rng, sc.zones)
    text = f"Put the {o1.display} on the {z1.display}, then put the {o2.display} on the {z2.display}."
    return dict(template="two_step", instruction=text, scene=sc,
                goals=(goal((o1.id, z1.id), (o2.id, z2.id)),), true_goal=0)


def t_all_shape(rng, ws):
    shape = _choice(rng, SHAPES)
    same = _pick(rng, [a for a in ALL_ATTRS if a.shape == shape], _n(rng, 2, 3))
    rest = _pick(rng, [a for a in ALL_ATTRS if a.shape != shape], _n(rng, 1, 2))
    sc = make_scene(rng, _shuffle(rng, same + rest), _random_places(rng, _n(rng, 2, 3)), ws)
    z = _choice(rng, sc.zones)
    pairs = [(o.id, z.id) for o in sc.objects if o.shape == shape]
    return dict(template="all_shape", instruction=f"Put all the {shape}s on the {z.display}.", scene=sc,
                goals=(goal(*pairs),), true_goal=0)


def t_all_color(rng, ws):
    color = _choice(rng, OBJECT_COLORS)
    same = _pick(rng, [a for a in ALL_ATTRS if a.color == color], _n(rng, 2, 3))
    rest = _pick(rng, [a for a in ALL_ATTRS if a.color != color], _n(rng, 1, 2))
    sc = make_scene(rng, _shuffle(rng, same + rest), _random_places(rng, _n(rng, 2, 3)), ws)
    z = _choice(rng, sc.zones)
    pairs = [(o.id, z.id) for o in sc.objects if o.color == color]
    return dict(template="all_color", instruction=f"Put every {color} object on the {z.display}.", scene=sc,
                goals=(goal(*pairs),), true_goal=0)


def t_sort(rng, ws):
    n = _n(rng, 3, 4)
    n_cubes = _n(rng, 1, n - 1)
    cubes = _pick(rng, [a for a in ALL_ATTRS if a.shape == "cube"], n_cubes)
    cyls = _pick(rng, [a for a in ALL_ATTRS if a.shape == "cylinder"], n - n_cubes)
    if len(cubes) > 3 or len(cyls) > 3:
        raise ValueError("a place holds at most 3 objects in this benchmark")
    sc = make_scene(rng, _shuffle(rng, cubes + cyls), _random_places(rng, _n(rng, 2, 3)), ws)
    z_cube, z_cyl = _pick(rng, list(sc.zones), 2)
    text = f"Sort the objects: cubes on the {z_cube.display}, cylinders on the {z_cyl.display}."
    pairs = [(o.id, z_cube.id if o.shape == "cube" else z_cyl.id) for o in sc.objects]
    return dict(template="sort", instruction=text, scene=sc, goals=(goal(*pairs),), true_goal=0)


# ----------------------------------------------------------------------------- ambiguous templates


def t_which_shape(rng, ws):
    shape = _choice(rng, SHAPES)
    same = _pick(rng, [a for a in ALL_ATTRS if a.shape == shape], _n(rng, 2, 3))
    rest = _pick(rng, [a for a in ALL_ATTRS if a.shape != shape], _n(rng, 1, 2))
    sc = make_scene(rng, _shuffle(rng, same + rest), _random_places(rng, _n(rng, 2, 3)), ws)
    z = _choice(rng, sc.zones)
    goals = tuple(goal((o.id, z.id)) for o in sc.objects if o.shape == shape)
    return dict(template="which_shape", instruction=f"Put the {shape} on the {z.display}.", scene=sc,
                goals=goals, true_goal=int(rng.integers(len(goals))), note=f"which {shape}")


def t_which_color(rng, ws):
    color = _choice(rng, OBJECT_COLORS)
    same = _pick(rng, [a for a in ALL_ATTRS if a.color == color], 2)
    rest = _pick(rng, [a for a in ALL_ATTRS if a.color != color], _n(rng, 1, 3))
    sc = make_scene(rng, _shuffle(rng, same + rest), _random_places(rng, _n(rng, 2, 3)), ws)
    z = _choice(rng, sc.zones)
    goals = tuple(goal((o.id, z.id)) for o in sc.objects if o.color == color)
    return dict(template="which_color", instruction=f"Put the {color} object on the {z.display}.", scene=sc,
                goals=goals, true_goal=int(rng.integers(len(goals))), note=f"which {color} object")


def t_which_place(rng, ws):
    kind = _choice(rng, PLACE_KINDS)
    same = _pick(rng, [p for p in ALL_PLACES if p[0] == kind], 2)
    extra = _pick(rng, [p for p in ALL_PLACES if p[0] != kind], _n(rng, 0, 1))
    sc = make_scene(rng, _random_objects(rng, _n(rng, 3, 5)), _shuffle(rng, same + extra), ws)
    o = _choice(rng, sc.objects)
    goals = tuple(goal((o.id, z.id)) for z in sc.zones if z.kind == kind)
    return dict(template="which_place", instruction=f"Put the {o.display} on the {kind}.", scene=sc,
                goals=goals, true_goal=int(rng.integers(len(goals))), note=f"which {kind}")


def t_two_step_ambiguous(rng, ws):
    shape = _choice(rng, SHAPES)
    other = "cylinder" if shape == "cube" else "cube"
    same = _pick(rng, [a for a in ALL_ATTRS if a.shape == shape], 2)
    first = _pick(rng, [a for a in ALL_ATTRS if a.shape == other], _n(rng, 1, 2))
    sc = make_scene(rng, _shuffle(rng, same + first), _random_places(rng, _n(rng, 2, 3)), ws)
    o1 = _choice(rng, [o for o in sc.objects if o.shape == other])
    z1, z2 = _choice(rng, sc.zones), _choice(rng, sc.zones)
    text = f"Put the {o1.display} on the {z1.display}, then put the {shape} on the {z2.display}."
    goals = tuple(goal((o1.id, z1.id), (o.id, z2.id)) for o in sc.objects if o.shape == shape)
    return dict(template="two_step_ambiguous", instruction=text, scene=sc, goals=goals,
                true_goal=int(rng.integers(len(goals))), note=f"which {shape}")


# ----------------------------------------------------------------------------- infeasible templates


def t_missing_object(rng, ws):
    sc = make_scene(rng, _random_objects(rng, _n(rng, 3, 5)), _random_places(rng, _n(rng, 2, 3)), ws)
    present = {(o.color, o.shape) for o in sc.objects}
    shapes = sorted({o.shape for o in sc.objects})
    absent = [(c, s) for s in shapes for c in OBJECT_COLORS if (c, s) not in present]
    color, shape = _choice(rng, absent)
    z = _choice(rng, sc.zones)
    return dict(template="missing_object", instruction=f"Put the {color} {shape} on the {z.display}.", scene=sc,
                goals=(), true_goal=None, note=f"there is no {color} {shape} on the table")


def t_missing_place(rng, ws):
    sc = make_scene(rng, _random_objects(rng, _n(rng, 3, 5)), _random_places(rng, _n(rng, 2, 3)), ws)
    present = {(z.kind, z.color) for z in sc.zones}
    kinds = sorted({z.kind for z in sc.zones})
    absent = [(k, c) for k in kinds for c in PLACE_COLORS if (k, c) not in present]
    kind, color = _choice(rng, absent)
    o = _choice(rng, sc.objects)
    return dict(template="missing_place", instruction=f"Put the {o.display} on the {color} {kind}.", scene=sc,
                goals=(), true_goal=None, note=f"there is no {color} {kind} on the table")


# ----------------------------------------------------------------------------- perturbed template


def t_perturbed(rng, ws):
    base = _choice(rng, (t_two_step, t_all_shape, t_all_color, t_sort))
    d = base(rng, ws)
    kind = "displace" if rng.random() < 0.5 else "drop"
    n_steps = len(d["goals"][0].placements)
    after = 1 if kind == "displace" else min(_n(rng, 1, 2), n_steps)
    d["template"] = f"{d['template']}+{kind}"
    d["perturbations"] = (Perturbation(kind, after),)
    return d


TEMPLATES = {
    "multi": (t_single, t_two_step, t_all_shape, t_all_color, t_sort),
    "ambiguous": (t_which_shape, t_which_color, t_which_place, t_two_step_ambiguous),
    "perturbed": (t_perturbed,),
    "infeasible": (t_missing_object, t_missing_place),
}

_SPLIT_CODES = {"calib": 1, "test": 2, "demo": 3}


def generate_task(family: str, rng, task_id: str, ws: Workspace | None = None) -> Task:
    ws = ws or Workspace()
    fns = TEMPLATES[family]
    for _ in range(200):
        fn = _choice(rng, fns)
        try:
            d = fn(rng, ws)
        except (LayoutError, ValueError):
            continue
        return Task(task_id=task_id, family=family, **d)
    raise RuntimeError(f"could not generate a {family} task")


def allocate(n: int, mix: dict[str, float]) -> dict[str, int]:
    """Split n tasks over the families in proportion to ``mix`` (largest-remainder rounding)."""
    total = sum(mix.get(f, 0.0) for f in FAMILIES)
    if total <= 0:
        raise ValueError("task mix is empty")
    raw = {f: n * mix.get(f, 0.0) / total for f in FAMILIES}
    counts = {f: int(raw[f]) for f in FAMILIES}
    left = n - sum(counts.values())
    for f in sorted(FAMILIES, key=lambda f: raw[f] - counts[f], reverse=True)[:left]:
        counts[f] += 1
    return counts


def build_suite(split: str, n: int, mix: dict[str, float], seed: int = 0, ws: Workspace | None = None) -> list[Task]:
    """Deterministic task list for one split ("calib", "test" or "demo")."""
    code = _SPLIT_CODES[split]
    tasks = []
    for fi, family in enumerate(FAMILIES):
        for i in range(allocate(n, mix)[family]):
            rng = np.random.default_rng([seed, code, fi, i])
            tasks.append(generate_task(family, rng, f"{split}-{family}-{i:04d}", ws))
    order = np.random.default_rng([seed, code, 99]).permutation(len(tasks))
    return [tasks[int(k)] for k in order]


def episode_seed(task_id: str, tag: str = "") -> int:
    return zlib.crc32(f"{task_id}|{tag}".encode())


def task_to_dict(task: Task) -> dict:
    return {
        "task_id": task.task_id,
        "family": task.family,
        "template": task.template,
        "instruction": task.instruction,
        "objects": [o.__dict__ for o in task.scene.objects],
        "places": [z.__dict__ for z in task.scene.zones],
        "goals": [list(map(list, g.placements)) for g in task.goals],
        "true_goal": task.true_goal,
        "perturbations": [p.__dict__ for p in task.perturbations],
        "note": task.note,
    }
