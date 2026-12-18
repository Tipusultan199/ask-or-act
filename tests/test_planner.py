import json
import math

from ask_or_act.actions import pick_place
from ask_or_act.llm.base import LLMClient, LLMReply
from ask_or_act.planner import PlanContext, Planner, Usage, extract_json, extract_list, letter_probs


class Scripted(LLMClient):
    """Replies by tag; records every call."""

    def __init__(self, replies: dict, logprobs: bool = True):
        self.replies = replies
        self.supports_logprobs = logprobs
        self.calls = []

    def chat(self, messages, *, max_tokens=256, temperature=0.0, logprobs=0, tag=""):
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
