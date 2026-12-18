"""The interface every world (fast symbolic or MuJoCo physics) implements."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from ..actions import Action
from ..scene import Scene


@dataclass
class ObjectState:
    x: float
    y: float
    z: float
    zone: str | None = None
    held: bool = False
    fallen: bool = False


@dataclass
class WorldState:
    objects: dict[str, ObjectState]
    holding: str | None = None

    def zone_of(self) -> dict[str, str | None]:
        return {oid: s.zone for oid, s in self.objects.items()}


@dataclass
class SkillResult:
    success: bool
    message: str
    sim_steps: int = 0
    info: dict = field(default_factory=dict)


class World(ABC):
    """A tabletop with one arm. ``frame_hook`` (if set) receives RGB frames while skills run."""

    name = "world"

    def __init__(self) -> None:
        self.frame_hook: Callable[[np.ndarray], None] | None = None

    @abstractmethod
    def reset(self, scene: Scene, seed: int = 0) -> None: ...

    @abstractmethod
    def state(self) -> WorldState: ...

    @abstractmethod
    def execute(self, action: Action, drop: bool = False) -> SkillResult:
        """Run one skill. ``drop=True`` makes the grasp slip during transport (a perturbation)."""

    @abstractmethod
    def displace(self, obj_id: str) -> str:
        """A person moves ``obj_id`` back onto free table space (a perturbation). Returns a description."""

    def render(self) -> np.ndarray | None:
        return None

    def close(self) -> None:
        return None

    def _emit(self) -> None:
        if self.frame_hook is not None:
            frame = self.render()
            if frame is not None:
                self.frame_hook(frame)
