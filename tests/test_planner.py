import json
import math
import random
import re

import pytest

from ask_or_act.actions import pick_place
from ask_or_act.llm.base import LLMClient, LLMReply
from ask_or_act.planner import PlanContext, Planner, Usage, extract_json, extract_list, letter_probs, strip_think
from ask_or_act.prompts import shuffle_scene


class Scripted(LLMClient):
    """Replies by tag; records every call."""

    def __init__(self, replies: dict, logprobs: bool = True):
        self.replies = replies
        self.supports_logprobs = logprobs
        self.calls = []

    def chat(self, messages, *, max_tokens=256, temperature=0.0, logprobs=0, tag="", think=False, seed=None):
        self.calls.append(tag)
        r = self.replies[tag]
        return r if isinstance(r, LLMReply) else LLMReply(r)


CTX = PlanContext("Put the red cube on the white tray.", "scene", [], ("red_cube", "blue_cylinder"),
                  ("white_tray", "black_mat"))


def test_extract_json_variants():
    assert extract_json('<think>{"x": 1}</think> sure: ```json\n{"options": ["done()"]}\n```') == {"options": ["done()"]}
    assert extract_json('{"a": "brace } in string", "b": 2}') == {"a": "brace } in string", "b": 2}
    assert extract_json("no json") is None
    assert extract_list("I would do pick_place(red_cube, white_tray) then done()", "options") == [
        "pick_place(red_cube, white_tray)", "done()"]


def test_letter_probs_merges_token_variants():
    top = {" A": math.log(0.5), "A": math.log(0.1), "(B": math.log(0.2), "**C": math.log(0.1), "Hello": math.log(0.1)}
    probs, mass = letter_probs(top, ["A", "B", "C"])
    assert abs(mass - 0.9) < 1e-9
    assert abs(probs["A"] - 0.6 / 0.9) < 1e-9 and abs(sum(probs.values()) - 1) < 1e-9
    probs, mass = letter_probs({"x": 0.0}, ["A", "B"])
    assert mass == 0 and probs == {"A": 0.5, "B": 0.5}


def test_options_dedupes_drops_invalid_and_scores_with_logprobs():
    llm = Scripted({
        "propose": json.dumps({"options": ["pick_place(red_cube, white_tray)", "pick_place(red cube, white_tray)",
                                           "pick_place(green_cube, white_tray)", "pick_place(red_cube, black_mat)"]}),
        "choose": LLMReply("A", top_logprobs={"A": math.log(0.8), "B": math.log(0.15), "C": math.log(0.05)}),
    })
    so = Planner(llm).options(CTX, Usage())
    assert so.options == [pick_place("red_cube", "white_tray"), pick_place("red_cube", "black_mat")]
    assert so.letters == ["A", "B"] and so.other == "C"
    assert abs(so.probs["A"] - 0.8) < 1e-9
    assert so.best() == ("A", pick_place("red_cube", "white_tray"))
    assert llm.calls == ["propose", "choose"]


def test_verbalized_fallback_when_backend_has_no_logprobs():
    llm = Scripted({
        "propose": '{"options": ["pick_place(red_cube, white_tray)"]}',
        "probs": 'Here you go: {"A": 0.9, "B": 0.3}',
    }, logprobs=False)
    usage = Usage()
    so = Planner(llm).options(CTX, usage)
    assert llm.calls == ["propose", "probs"]
    assert abs(so.probs["A"] - 0.75) < 1e-9 and usage.calls == 2


def test_unparseable_proposal_gives_only_the_other_option():
    llm = Scripted({"propose": "I cannot help with that.",
                    "choose": LLMReply("A", top_logprobs={"A": 0.0})})
    usage = Usage()
    so = Planner(llm).options(CTX, usage)
    assert so.options == [] and so.other == "A" and usage.parse_failures == 1
    assert so.best() is None


def test_act_and_plan():
    llm = Scripted({"act": '{"ask": "Which tray?"}', "plan": '{"plan": ["pick_place(red_cube, white_tray)", "done()"]}'})
    p = Planner(llm)
    assert p.act(CTX, Usage()) == (None, "Which tray?")
    assert [str(a) for a in p.plan(CTX, Usage())] == ["pick_place(red_cube, white_tray)", "done()"]


TWO = json.dumps({"options": ["pick_place(red_cube, white_tray)", "pick_place(red_cube, black_mat)"]})
SCENE = "Objects:\n- red_cube: red cube, on the table\n- blue_cylinder: blue cylinder, on the table\nPlaces:\n" \
        "- white_tray: white tray, front left\n- black_mat: black mat, back right\nGripper: empty"
CTX2 = PlanContext("Put the red cube on the tray.", SCENE, [], ("red_cube", "blue_cylinder"), ("white_tray", "black_mat"))


class Picker(LLMClient):
    """Proposes TWO; when scoring, picks the option whose text contains ``favourite``, or letter A if None."""

    supports_logprobs = True

    def __init__(self, favourite=None):
        self.favourite = favourite
        self.scored = []  # the scoring prompts it was shown

    def chat(self, messages, *, max_tokens=256, temperature=0.0, logprobs=0, tag="", think=False, seed=None):
        prompt = messages[-1]["content"]
        if tag == "propose":
            return LLMReply(TWO)
        self.scored.append(prompt)
        listed = re.findall(r"^([A-H])\) (.+)$", prompt, re.M)
        letter = "A" if self.favourite is None else next(k for k, text in listed if self.favourite in text)
        return LLMReply(letter, top_logprobs={letter: 0.0})


def test_rotated_scoring_maps_choices_back_to_options():
    so = Planner(Picker("black_mat"), perm_k=2).options(CTX2, Usage())  # picks by content: stays sure
    assert so.probs["B"] == pytest.approx(1.0) and so.probs["A"] == pytest.approx(0.0)
    assert so.shows == [["B", 1.0], ["B", 1.0]]
    so = Planner(Picker(None), perm_k=2).options(CTX2, Usage())  # picks by position: spread out
    assert so.probs["A"] == pytest.approx(0.5) and so.probs["B"] == pytest.approx(0.5)
    assert so.to_dict()["presentations"] == [["A", 1.0], ["B", 1.0]]


def test_scene_shuffle_only_reorders_lines_within_each_list():
    out = shuffle_scene(SCENE, random.Random(3)).split("\n")
    assert sorted(out) == sorted(SCENE.split("\n"))
    assert out[0] == "Objects:" and out[3] == "Places:" and out[-1] == "Gripper: empty"
    llm = Picker("white_tray")
    Planner(llm, perm_k=4, permute_scene=True).options(CTX2, Usage())
    assert SCENE in llm.scored[0]  # presentation 1 is the plain prompt
    assert len(llm.scored) == 4 and all(p.count("- ") == SCENE.count("- ") + 0 for p in llm.scored[1:])


class Thinker(LLMClient):
    """Proposes with ``think_reply`` when reasoning is on, and with one done() option otherwise."""

    supports_logprobs = True

    def __init__(self, think_reply):
        self.think_reply = think_reply
        self.calls = []

    def chat(self, messages, *, max_tokens=256, temperature=0.0, logprobs=0, tag="", think=False, seed=None):
        self.calls.append((tag, think, temperature, seed is not None))
        if tag == "propose":
            if think:
                return LLMReply(self.think_reply, finish="stop" if "</think>" in self.think_reply else "length")
            return LLMReply('{"options": ["done()"]}')
        return LLMReply("A", top_logprobs={"A": 0.0}, finish="length")  # as vLLM: one token, then the limit


def test_reasoning_reply_is_read_after_the_reasoning():
    llm = Thinker('<think>maybe {"options": ["pick_place(red_cube, black_mat)"]}?</think>\n'
                  '{"options": ["pick_place(red_cube, white_tray)"]}')
    so = Planner(llm, think=["propose"]).options(CTX, Usage())
    assert [str(a) for a in so.options] == ["pick_place(red_cube, white_tray)"]
    assert llm.calls == [("propose", True, 0.6, True), ("choose", False, 0.0, False)]


def test_cut_off_reasoning_is_asked_again_without_reasoning():
    llm = Thinker('<think>they want {"options": ["pick_place(red_cube, black_mat)"]} or')
    usage = Usage()
    so = Planner(llm, think=["propose"]).options(CTX, usage)
    assert [str(a) for a in so.options] == ["done()"]  # the retry, never the draft inside the reasoning
    assert usage.think_retries == 1 and usage.truncated == 1  # the scoring call's one token is no cut-off
    assert [c[:2] for c in llm.calls] == [("propose", True), ("propose", False), ("choose", False)]
    assert strip_think("<think>a</think>b") == "b" and strip_think("<think>cut") == "" and strip_think("x") == "x"
    with pytest.raises(ValueError):
        Planner(llm, think=["choose"])
