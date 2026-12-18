"""A fast, physics-free world with the same interface as the MuJoCo world.

Used for unit tests, CI and quick checks of the agent logic. Grasp failures happen at a chosen
rate; perturbations behave as in the physics world. Reported robot results come from the MuJoCo
world (``world.type: robosuite``).
"""

from __future__ import annotations

import math

import numpy as np

from ..actions import PICK_PLACE, Action
from ..scene import RGBA, TABLE_Z, Scene, Workspace, ZoneSpec, sample_free_spot
from .base import ObjectState, SkillResult, World, WorldState


class SymbolicWorld(World):
    name = "symbolic"

    def __init__(self, grasp_failure_rate: float = 0.0, ws: Workspace | None = None, image_size=(480, 400)):
        super().__init__()
        self.grasp_failure_rate = float(grasp_failure_rate)
        self.ws = ws or Workspace()
        self.image_size = tuple(image_size)
        self.scene: Scene | None = None

    def reset(self, scene: Scene, seed: int = 0) -> None:
        self.scene = scene
        self.rng = np.random.default_rng(seed)
        self.pos = {o.id: (o.x, o.y) for o in scene.objects}
        self.zone: dict[str, str | None] = {o.id: None for o in scene.objects}
        self._emit()

    def state(self) -> WorldState:
        objects = {
            o.id: ObjectState(self.pos[o.id][0], self.pos[o.id][1], TABLE_Z + o.half_z, self.zone[o.id])
            for o in self.scene.objects
        }
        return WorldState(objects, None)

    def _free_slot(self, zone: ZoneSpec, moving: str) -> tuple[float, float] | None:
        occupied = [self.pos[k] for k, z in self.zone.items() if z == zone.id and k != moving]
        for sx, sy in zone.slots():
            if all(math.hypot(sx - ox, sy - oy) >= 0.05 for ox, oy in occupied):
                return sx, sy
        return None

    def execute(self, action: Action, drop: bool = False) -> SkillResult:
        if action.kind != PICK_PLACE:
            return SkillResult(True, "nothing to move")
        try:
            obj = self.scene.object(action.obj)
            zone = self.scene.zone(action.place)
        except KeyError as err:
            return SkillResult(False, f"unknown name {err}")
        if self.rng.random() < self.grasp_failure_rate:
            self._emit()
            return SkillResult(False, f"the grasp failed; the {obj.display} is still where it was")
        if drop:
            taken = [p for k, p in self.pos.items() if k != obj.id]
            self.pos[obj.id] = sample_free_spot(self.rng, self.scene.zones, taken, obj.half_xy, self.ws)
            self.zone[obj.id] = None
            self._emit()
            return SkillResult(False, f"the {obj.display} slipped out of the gripper and fell on the table")
        slot = self._free_slot(zone, obj.id)
        if slot is None:
            return SkillResult(False, f"there is no free space left on the {zone.display}")
        self.pos[obj.id] = slot
        self.zone[obj.id] = zone.id
        self._emit()
        return SkillResult(True, f"the {obj.display} is now on the {zone.display}")

    def displace(self, obj_id: str) -> str:
        obj = self.scene.object(obj_id)
        taken = [p for k, p in self.pos.items() if k != obj_id]
        self.pos[obj_id] = sample_free_spot(self.rng, self.scene.zones, taken, obj.half_xy, self.ws)
        self.zone[obj_id] = None
        self._emit()
        return f"a person moved the {obj.display} back onto the table"

    # ------------------------------------------------------------------ top-down picture for demos

    def render(self) -> np.ndarray | None:
        if self.scene is None:
            return None
        from PIL import Image, ImageDraw

        w, h = self.image_size
        pad = 20
        (x0, x1), (y0, y1) = self.ws.x_range, self.ws.y_range
        scale = min((w - 2 * pad) / (y1 - y0), (h - 2 * pad) / (x1 - x0))

        def px(x: float, y: float) -> tuple[float, float]:
            # seen from above with the robot at the bottom: +x points up, +y points left
            return pad + (y1 - y) * scale, pad + (x1 - x) * scale

        img = Image.new("RGB", (w, h), (205, 190, 165))
        d = ImageDraw.Draw(img)
        for z in self.scene.zones:
            ax, ay = px(z.x + z.half, z.y + z.half)
            bx, by = px(z.x - z.half, z.y - z.half)
            d.rectangle([ax, ay, bx, by], fill=_rgb(z.color), outline=(60, 60, 60), width=2)
        for o in self.scene.objects:
            cx, cy = px(*self.pos[o.id])
            r = o.half_xy * scale
            if o.shape == "cube":
                d.rectangle([cx - r, cy - r, cx + r, cy + r], fill=_rgb(o.color), outline=(20, 20, 20))
            else:
                d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=_rgb(o.color), outline=(20, 20, 20))
        d.text((pad, h - pad + 4), "robot", fill=(40, 40, 40))
        return np.asarray(img)


def _rgb(color: str) -> tuple[int, int, int]:
    r, g, b, _ = RGBA[color]
    return int(r * 255), int(g * 255), int(b * 255)
