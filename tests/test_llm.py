import json
import math

from ask_or_act.llm import make_llm
from ask_or_act.llm.base import LLMClient, LLMReply
from ask_or_act.llm.cache import CachedLLM
from ask_or_act.llm.openai_compat import OpenAICompatClient


class Counting(LLMClient):
    name = "counting"

    def __init__(self):
        self.n = 0

    def chat(self, messages, *, max_tokens=256, temperature=0.0, logprobs=0, tag="", think=False, seed=None):
        self.n += 1
        return LLMReply(f"reply {self.n}", {"A": -0.1} if logprobs else None, 10, 2, 0.5)


def test_cache_hits_and_persists(tmp_path):
    path = str(tmp_path / "c" / "llm.jsonl")
    inner = Counting()
    llm = CachedLLM(inner, path)
    msgs = [{"role": "user", "content": "hi"}]
    a = llm.chat(msgs, logprobs=5)
    b = llm.chat(msgs, logprobs=5)
    assert inner.n == 1 and b.cached and b.text == a.text and b.top_logprobs == {"A": -0.1}
    llm.chat(msgs, logprobs=0)  # different request
    llm.chat(msgs, temperature=0.7)  # sampling is never cached
    llm.chat(msgs, temperature=0.7)
    assert inner.n == 4
    inner2 = Counting()
    again = CachedLLM(inner2, path).chat(msgs, logprobs=5)
    assert inner2.n == 0 and again.text == a.text


class FakeResp:
    def __init__(self, status, data):
        self.status_code, self._data, self.text = status, data, json.dumps(data)

    def json(self):
        return self._data


class FakeSession:
    def __init__(self, responses):
        self.responses, self.bodies = list(responses), []

    def post(self, url, json=None, headers=None, timeout=None):
        self.bodies.append(json)
        return self.responses.pop(0)

    def close(self):
        pass


def test_openai_compat_parses_first_token_logprobs(monkeypatch):
    monkeypatch.setattr("time.sleep", lambda s: None)
    data = {"choices": [{"message": {"content": "B"}, "logprobs": {"content": [
        {"token": "B", "logprob": math.log(0.7), "top_logprobs": [{"token": "B", "logprob": math.log(0.7)},
                                                                  {"token": "A", "logprob": math.log(0.2)}]}]}}],
            "usage": {"prompt_tokens": 120, "completion_tokens": 1}}
    c = OpenAICompatClient("m", extra_body={"chat_template_kwargs": {"enable_thinking": False}})
    c.session = FakeSession([FakeResp(503, {"error": "loading"}), FakeResp(200, data)])
    r = c.chat([{"role": "user", "content": "x"}], max_tokens=1, logprobs=5)
    assert r.text == "B" and abs(r.top_logprobs["A"] - math.log(0.2)) < 1e-9 and r.prompt_tokens == 120
    body = c.session.bodies[-1]
    assert body["logprobs"] is True and body["top_logprobs"] == 5
    assert body["chat_template_kwargs"] == {"enable_thinking": False}


def test_make_llm_mock_and_env_url(monkeypatch, tmp_path):
    assert make_llm({"llm": {"backend": "mock"}}).name == "mock"
    monkeypatch.setenv("ASK_OR_ACT_LLM_URL", "http://node42:8123/v1")
    llm = make_llm({"llm": {"backend": "vllm", "model": "Qwen/Qwen3-8B"}}, out_dir=str(tmp_path))
    assert isinstance(llm, CachedLLM) and llm.inner.base_url == "http://node42:8123/v1"


def test_cache_keys_reasoning_and_seeded_sampling(tmp_path):
    inner = Counting()
    llm = CachedLLM(inner, str(tmp_path / "c.jsonl"))
    msgs = [{"role": "user", "content": "hi"}]
    a = llm.chat(msgs, temperature=0.6, think=True, seed=7)
    b = llm.chat(msgs, temperature=0.6, think=True, seed=7)
    assert inner.n == 1 and b.cached and b.text == a.text  # seeded sampling repeats, so it is cached
    llm.chat(msgs, temperature=0.6, think=True, seed=8)  # another seed
    llm.chat(msgs, think=True)  # greedy with reasoning
    llm.chat(msgs)  # greedy without
    assert inner.n == 4


def test_openai_compat_sets_reasoning_per_call():
    data = {"choices": [{"message": {"content": "<think>x</think>{}"}, "finish_reason": "length"}], "usage": {}}
    c = OpenAICompatClient("m", extra_body={"chat_template_kwargs": {"enable_thinking": False}})
    c.session = FakeSession([FakeResp(200, data)])
    r = c.chat([{"role": "user", "content": "x"}], max_tokens=100, temperature=0.6, think=True, seed=5)
    body = c.session.bodies[-1]
    assert body["chat_template_kwargs"] == {"enable_thinking": True} and body["seed"] == 5
    assert body["top_p"] == 0.95 and body["top_k"] == 20 and r.finish == "length"
    assert body["skip_special_tokens"] is False
