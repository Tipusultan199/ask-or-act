from ask_or_act.actions import DONE_ACTION, INFEASIBLE_ACTION, describe_action, parse_action, pick_place

OBJS = ("red_cube", "blue_cylinder", "small_green_cube", "large_green_cube")
PLACES = ("white_tray", "black_mat")


def test_parse_basic_forms():
    assert parse_action("pick_place(red_cube, white_tray)", OBJS, PLACES) == pick_place("red_cube", "white_tray")
    assert parse_action("  pick_place( 'red cube' , \"White Tray\" ) ", OBJS, PLACES) == pick_place("red_cube", "white_tray")
    assert parse_action("pick_place(object=red_cube, place=the black mat)", OBJS, PLACES) == pick_place("red_cube", "black_mat")
    assert parse_action("done()") == DONE_ACTION
    assert parse_action("report_infeasible()") == INFEASIBLE_ACTION


def test_parse_skips_other_calls_and_prose():
    text = "Option (A) seems best: pick_place(blue_cylinder, black_mat)."
    assert parse_action(text, OBJS, PLACES) == pick_place("blue_cylinder", "black_mat")


def test_parse_rejects_unknown_or_ambiguous_names():
    assert parse_action("pick_place(purple_cube, white_tray)", OBJS, PLACES) is None
    assert parse_action("pick_place(green_cube, white_tray)", OBJS, PLACES) is None  # small or large?
    assert parse_action("pick_place(small_green, white_tray)", OBJS, PLACES) == pick_place("small_green_cube", "white_tray")
    assert parse_action("move(red_cube)", OBJS, PLACES) is None
    assert parse_action("no action here") is None
    assert parse_action(None) is None


def test_str_round_trip_and_describe():
    a = pick_place("red_cube", "white_tray")
    assert parse_action(str(a), OBJS, PLACES) == a
    assert describe_action(a) == "put the red cube on the white tray"
    assert "finished" in describe_action(DONE_ACTION)
