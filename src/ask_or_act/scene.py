"""Tabletop scenes: objects, places to put them, and collision-free random layouts.

Coordinates are metres in the simulator's world frame. The robot base sits at negative x and
faces +x; +y is the robot's left. The table top is at z = TABLE_Z.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass
from typing import NamedTuple

TABLE_Z = 0.8

RGBA = {
    "red": (0.86, 0.16, 0.16, 1.0),
    "green": (0.16, 0.62, 0.28, 1.0),
    "blue": (0.16, 0.36, 0.86, 1.0),
    "yellow": (0.95, 0.80, 0.12, 1.0),
    "orange": (0.96, 0.50, 0.10, 1.0),
    "purple": (0.56, 0.26, 0.76, 1.0),
    # colours used only for places
    "white": (0.96, 0.96, 0.96, 1.0),
    "black": (0.10, 0.10, 0.10, 1.0),
    "pink": (0.96, 0.58, 0.74, 1.0),
    "teal": (0.08, 0.58, 0.58, 1.0),
}
OBJECT_COLORS = ("red", "green", "blue", "yellow", "orange", "purple")
PLACE_COLORS = ("white", "black", "pink", "teal")
PLACE_KINDS = ("tray", "mat")
SHAPES = ("cube", "cylinder")
SIZES = ("small", "large")

# (half width or radius, half height) in metres
DIMENSIONS = {
    ("cube", "small"): (0.020, 0.020),
    ("cube", "large"): (0.025, 0.025),
    ("cylinder", "small"): (0.019, 0.030),
    ("cylinder", "large"): (0.024, 0.036),
}


class LayoutError(RuntimeError):
    """Random placement could not find a collision-free layout."""


class ObjAttr(NamedTuple):
    shape: str
    color: str
    size: str


@dataclass(frozen=True)
class Workspace:
    """Where things may be placed on the table, and how far apart they must be."""

    x_range: tuple[float, float] = (-0.16, 0.14)
    y_range: tuple[float, float] = (-0.26, 0.26)
    zone_half: float = 0.07
    object_spacing: float = 0.085  # centre to centre; the open gripper needs room on both sides
    zone_clearance: float = 0.02
    zone_spacing: float = 0.03
    max_tries: int = 400


@dataclass(frozen=True)
class ObjectSpec:
    id: str
    shape: str
    color: str
    size: str
    x: float
    y: float
    yaw: float = 0.0

    @property
    def half_xy(self) -> float:
        return DIMENSIONS[(self.shape, self.size)][0]

    @property
    def half_z(self) -> float:
        return DIMENSIONS[(self.shape, self.size)][1]

    @property
    def display(self) -> str:
        return self.id.replace("_", " ")


@dataclass(frozen=True)
class ZoneSpec:
    """A flat place on the table (a tray or a mat) that objects can be put on."""

    id: str
    kind: str
    color: str
    x: float
    y: float
    half: float

    @property
    def display(self) -> str:
        return f"{self.color} {self.kind}"

    def contains(self, x: float, y: float, margin: float = 0.0) -> bool:
        return abs(x - self.x) <= self.half + margin and abs(y - self.y) <= self.half + margin

    def slots(self) -> list[tuple[float, float]]:
        """Four put-down spots, one per quadrant, far enough apart for the largest object."""
        q = self.half * 0.5
        return [(self.x + dx, self.y + dy) for dx, dy in ((q, q), (-q, -q), (q, -q), (-q, q))]


@dataclass(frozen=True)
class Scene:
    objects: tuple[ObjectSpec, ...]
    zones: tuple[ZoneSpec, ...]

    def object(self, oid: str) -> ObjectSpec:
        for o in self.objects:
            if o.id == oid:
                return o
        raise KeyError(oid)

    def zone(self, zid: str) -> ZoneSpec:
        for z in self.zones:
            if z.id == zid:
                return z
        raise KeyError(zid)

    @property
    def object_ids(self) -> tuple[str, ...]:
        return tuple(o.id for o in self.objects)

    @property
    def zone_ids(self) -> tuple[str, ...]:
        return tuple(z.id for z in self.zones)


def object_ids_for(attrs: list[ObjAttr]) -> list[str]:
    """Ids are colour_shape; the size is added when two objects share colour and shape."""
    if len(set(attrs)) != len(attrs):
        raise ValueError("two objects have the same shape, colour and size")
    counts = Counter((a.color, a.shape) for a in attrs)
    return [
        f"{a.size}_{a.color}_{a.shape}" if counts[(a.color, a.shape)] > 1 else f"{a.color}_{a.shape}"
        for a in attrs
    ]


def _uniform(rng, lo: float, hi: float) -> float:
    return float(rng.uniform(lo, hi))


def _sample_zone(rng, zones: list[ZoneSpec], ws: Workspace) -> tuple[float, float]:
    h = ws.zone_half
    for _ in range(ws.max_tries):
        x = _uniform(rng, ws.x_range[0] + h, ws.x_range[1] - h)
        y = _uniform(rng, ws.y_range[0] + h, ws.y_range[1] - h)
        if all(max(abs(x - z.x), abs(y - z.y)) >= 2 * h + ws.zone_spacing for z in zones):
            return x, y
    raise LayoutError("could not place all places without overlap")


def sample_free_spot(rng, zones, taken: list[tuple[float, float]], radius: float, ws: Workspace) -> tuple[float, float]:
    """A table spot outside every place and away from the positions in ``taken``."""
    for _ in range(ws.max_tries):
        x = _uniform(rng, ws.x_range[0] + radius, ws.x_range[1] - radius)
        y = _uniform(rng, ws.y_range[0] + radius, ws.y_range[1] - radius)
        if any(z.contains(x, y, margin=radius + ws.zone_clearance) for z in zones):
            continue
        if any(math.hypot(x - tx, y - ty) < ws.object_spacing for tx, ty in taken):
            continue
        return x, y
    raise LayoutError("no free spot left on the table")


def make_scene(rng, objects: list[ObjAttr], places: list[tuple[str, str]], ws: Workspace | None = None) -> Scene:
    """Lay out ``objects`` and ``places`` (kind, colour) at random, collision-free positions."""
    ws = ws or Workspace()
    if len(set(places)) != len(places):
        raise ValueError("duplicate place")
    ids = object_ids_for(list(objects))
    zones: list[ZoneSpec] = []
    for kind, color in places:
        x, y = _sample_zone(rng, zones, ws)
        zones.append(ZoneSpec(f"{color}_{kind}", kind, color, x, y, ws.zone_half))
    specs: list[ObjectSpec] = []
    taken: list[tuple[float, float]] = []
    for oid, a in zip(ids, objects):
        radius = DIMENSIONS[(a.shape, a.size)][0]
        x, y = sample_free_spot(rng, zones, taken, radius, ws)
        yaw = _uniform(rng, 0.0, math.pi / 2) if a.shape == "cube" else 0.0
        specs.append(ObjectSpec(oid, a.shape, a.color, a.size, x, y, yaw))
        taken.append((x, y))
    return Scene(tuple(specs), tuple(zones))


def region_name(x: float, y: float, ws: Workspace | None = None) -> str:
    """Coarse location as seen from the robot: near/middle/far and right/center/left."""
    ws = ws or Workspace()
    fx = (x - ws.x_range[0]) / (ws.x_range[1] - ws.x_range[0])
    fy = (y - ws.y_range[0]) / (ws.y_range[1] - ws.y_range[0])
    depth = "near" if fx < 1 / 3 else ("far" if fx > 2 / 3 else "middle")
    side = "right" if fy < 1 / 3 else ("left" if fy > 2 / 3 else "center")
    if depth == "middle" and side == "center":
        return "center"
    return f"{depth} {side}"
