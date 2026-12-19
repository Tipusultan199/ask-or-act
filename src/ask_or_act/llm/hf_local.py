"""Run a Hugging Face chat model in-process with transformers (no server needed).

Slower than vLLM because requests are not batched, but simple to set up for small runs.
"""

from __future__ import annotations

import time

from .base import LLMClient, LLMReply


class HFLocalClient(LLMClient):
    supports_logprobs = True

    def __init__(self, model: str, device_map: str | None = "auto", dtype: str = "auto", chat_template_kwargs: dict | None = None):
        import torch
        import transformers
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.name = model
        self.kw = dict(chat_template_kwargs or {})
        self.tok = AutoTokenizer.from_pretrained(model)
        dtype_arg = "dtype" if int(transformers.__version__.split(".")[0]) >= 5 else "torch_dtype"
        if not torch.cuda.is_available():
            device_map = None
        self.model = AutoModelForCausalLM.from_pretrained(model, device_map=device_map, **{dtype_arg: dtype})
        self.model.eval()

    def _encode(self, messages, think: bool = False):
        kw = {**self.kw, "enable_thinking": bool(think)}  # templates without a reasoning mode ignore it
        enc = self.tok.apply_chat_template(
            messages, add_generation_prompt=True, return_tensors="pt", return_dict=True, **kw
        )
        return {k: v.to(self.model.device) for k, v in enc.items()}

    def _top(self, logits, k: int) -> dict[str, float]:
        logp = self.torch.log_softmax(logits.float(), dim=-1)
        vals, idx = logp.topk(k)
        top: dict[str, float] = {}
        for v, i in zip(vals.tolist(), idx.tolist()):
            s = self.tok.decode([i])
            top[s] = max(top.get(s, float("-inf")), v)
        return top

    def chat(self, messages, *, max_tokens=256, temperature=0.0, logprobs=0, tag="", think=False,
             seed=None) -> LLMReply:
        t0 = time.perf_counter()
        enc = self._encode(messages, think)
        if seed is not None:
            self.torch.manual_seed(int(seed))
        n_in = int(enc["input_ids"].shape[1])
        with self.torch.no_grad():
            if logprobs and max_tokens <= 1:
                logits = self.model(**enc).logits[0, -1]
                top = self._top(logits, logprobs)
                text = max(top, key=top.get)
                return LLMReply(text, top, n_in, 1, time.perf_counter() - t0)
            gen = {"max_new_tokens": max_tokens, "do_sample": temperature > 0}
            if temperature > 0:
                gen["temperature"] = temperature
            pad = self.tok.pad_token_id if self.tok.pad_token_id is not None else self.tok.eos_token_id
            out = self.model.generate(**enc, **gen, pad_token_id=pad, output_scores=bool(logprobs), return_dict_in_generate=True)
        seq = out.sequences[0, n_in:]
        text = self.tok.decode(seq, skip_special_tokens=True)
        top = self._top(out.scores[0][0], logprobs) if logprobs else None
        return LLMReply(text, top, n_in, int(seq.shape[0]), time.perf_counter() - t0)
