"""YAML configuration with defaults and command-line overrides (``--set a.b=value``)."""

from __future__ import annotations

import copy

import yaml

DEFAULTS: dict = {
    "name": "run",
    "seed": 0,
    "world": {"type": "symbolic", "grasp_failure_rate": 0.0},
    "llm": {
        "backend": "mock",
        "model": None,
        "base_url": "http://127.0.0.1:8000/v1",
        "scoring": "logprob",
        "max_options": 4,
        "top_logprobs": 20,
        "max_tokens": 256,
        "think": [],  # calls that use the model's reasoning mode: any of propose, act, plan
        "think_max_tokens": 3072,
        "think_temperature": 0.6,
        "perm_k": 1,  # score each step this many times, options rotated, and average
        "permute_scene": False,  # also shuffle the scene's lists in presentations 2..perm_k
        "cache": True,
        "extra_body": {},
        "chat_template_kwargs": {},
        "mock": {},
    },
    "tasks": {
        "calib": 40,
        "test": 40,
        "mix": {"multi": 0.30, "ambiguous": 0.30, "perturbed": 0.25, "infeasible": 0.15},
    },
    "policies": [
        "never",
        "always",
        "self",
        "open_loop",
        {"threshold": [0.5, 0.7, 0.9]},
        {"conformal": [0.05, 0.1, 0.15, 0.2, 0.25]},
    ],
    "episode": {"step_factor": 2, "extra_steps": 4, "max_consecutive_questions": 3, "dialogue_in_history": False,
                "report_disturbances": True},
    "run": {"workers": 1, "out_dir": "results/{name}"},
}


def deep_merge(base: dict, extra: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (extra or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def apply_overrides(cfg: dict, overrides: list[str]) -> dict:
    """Apply ``key.sub=value`` strings; values are parsed as YAML (numbers, lists, booleans)."""
    cfg = copy.deepcopy(cfg)
    for item in overrides or []:
        key, sep, raw = item.partition("=")
        if not sep:
            raise ValueError(f"override must look like key=value, got {item!r}")
        node = cfg
        parts = key.strip().split(".")
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = yaml.safe_load(raw)
    return cfg


def load_config(path: str | None = None, overrides: list[str] | None = None) -> dict:
    user = {}
    if path:
        with open(path, encoding="utf-8") as fh:
            user = yaml.safe_load(fh) or {}
    cfg = apply_overrides(deep_merge(DEFAULTS, user), overrides or [])
    if cfg["llm"]["backend"] != "mock" and not cfg["llm"].get("model"):
        raise ValueError("llm.model must be set for real backends")
    return cfg


def out_dir_for(cfg: dict, override: str | None = None) -> str:
    return override or cfg["run"]["out_dir"].format(name=cfg["name"])
