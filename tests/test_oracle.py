from ask_or_act.actions import DONE_ACTION, INFEASIBLE_ACTION, pick_place
from ask_or_act.oracle import correct_next_actions, filter_goals, goal_satisfied, step_is_ambiguous
from ask_or_act.tasks import build_suite, goal

MIX = {"multi": 0.3, "ambiguous": 0.3, "perturbed": 0.25, "infeasible": 0.15}


def test_correct_next_actions():
    g = goal(("a", "t"), ("b", "m"))
    zone_of = {"a": None, "b": None, "c": None}
    assert correct_next_actions(zone_of, g) == {pick_place("a", "t"), pick_place("b", "m")}
    zone_of["a"] = "t"
    assert correct_next_actions(zone_of, g) == {pick_place("b", "m")}
    zone_of["b"] = "m"
    assert correct_next_actions(zone_of, g) == {DONE_ACTION}
    assert correct_next_actions(zone_of, None) == {INFEASIBLE_ACTION}


def test_goal_satisfied_is_exact():
    g = goal(("a", "t"))
    assert goal_satisfied({"a": "t", "b": None}, g)
    assert not goal_satisfied({"a": "t", "b": "t"}, g)  # an extra object on a place
    assert not goal_satisfied({"a": None, "b": None}, g)
    assert not goal_satisfied({"a": "t"}, None)


def test_ambiguity_and_goal_filtering():
    task = next(t for t in build_suite("test", 40, MIX, 0) if t.template == "which_place")
    zone_of = {o: None for o in task.scene.object_ids}
    ids = list(range(len(task.goals)))
    assert step_is_ambiguous(task, ids, zone_of)
    (obj, place), = task.goal.placements
    kept = filter_goals(task, ids, pick_place(obj, place), zone_of)
    assert kept == [task.true_goal]
    assert not step_is_ambiguous(task, kept, zone_of)
