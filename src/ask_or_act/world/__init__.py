"""Worlds the agent can act in."""

from __future__ import annotations

from .base import ObjectState, SkillResult, World, WorldState
from .symbolic import SymbolicWorld

__all__ = ["ObjectState", "SkillResult", "World", "WorldState", "SymbolicWorld", "make_world"]


def make_world(cfg: dict) -> World:
    """Build the world named in ``cfg["world"]["type"]`` ("symbolic" or "robosuite")."""
    wcfg = cfg.get("world", {})
    kind = wcfg.get("type", "symbolic")
    if kind == "symbolic":
        return SymbolicWorld(grasp_failure_rate=wcfg.get("grasp_failure_rate", 0.0))
    if kind == "robosuite":
        from .robosuite_world import RobosuiteWorld  # imported lazily: needs robosuite + MuJoCo

        return RobosuiteWorld(**{k: v for k, v in wcfg.items() if k != "type"})
    raise ValueError(f"unknown world type {kind!r}")
