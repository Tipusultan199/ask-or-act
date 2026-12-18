import math

import pytest

from ask_or_act.scene import Workspace
from ask_or_act.tasks import FAMILIES, allocate, build_suite, episode_seed, task_to_dict

MIX = {"multi": 0.3, "ambiguous": 0.3, "perturbed": 0.25, "infeasible": 0.15}


@pytest.fixture(scope="module")
def suite():
    return build_suite("test", 120, MIX, seed=0)


def test_allocation():
    assert allocate(40, MIX) == {"multi": 12, "ambiguous": 12, "perturbed": 10, "infeasible": 6}
    assert sum(allocate(7, MIX).values()) == 7


def test_deterministic_and_splits_differ(suite):
    again = build_suite("test", 120, MIX, seed=0)
    assert [task_to_dict(t) for t in suite] == [task_to_dict(t) for t in again]
    calib = build_suite("calib", 120, MIX, seed=0)
    assert {t.instruction + str(t.scene) for t in calib}.isdisjoint({t.instruction + str(t.scene) for t in suite})


def test_family_properties(suite):
    for t in suite:
        assert t.family in FAMILIES
        objs, places = set(t.scene.object_ids), set(t.scene.zone_ids)
        for g in t.goals:
            for o, z in g.placements:
                assert o in objs and z in places
        if t.family == "ambiguous":
            assert len(t.goals) >= 2 and t.feasible
        elif t.family == "infeasible":
            assert not t.feasible and t.goals == () and t.note
        else:
            assert len(t.goals) == 1 and t.feasible
        if t.family == "perturbed":
            assert len(t.perturbations) == 1
            assert 1 <= t.perturbations[0].after <= t.n_steps
        else:
            assert t.perturbations == ()


def test_layout_constraints(suite):
    ws = Workspace()
    for t in suite:
        for o in t.scene.objects:
            assert ws.x_range[0] <= o.x <= ws.x_range[1] and ws.y_range[0] <= o.y <= ws.y_range[1]
            for z in t.scene.zones:
                assert not z.contains(o.x, o.y, margin=o.half_xy)
        objs = t.scene.objects
        for i in range(len(objs)):
            for j in range(i + 1, len(objs)):
                assert math.hypot(objs[i].x - objs[j].x, objs[i].y - objs[j].y) >= ws.object_spacing - 1e-9


def test_episode_seed_stable():
    assert episode_seed("test-multi-0001", "never") == episode_seed("test-multi-0001", "never")
    assert episode_seed("test-multi-0001", "never") != episode_seed("test-multi-0001", "always")
