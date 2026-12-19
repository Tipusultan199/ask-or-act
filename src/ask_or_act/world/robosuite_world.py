"""MuJoCo physics world: a Kinova Gen3 arm with a Robotiq 2F-85 gripper, built on robosuite 1.5.

The planner calls one skill, ``pick_place(object, place)``. The skill is a scripted
operational-space controller: move above the object, turn the gripper to fit it, descend, close,
lift, carry, lower onto a free spot of the place, open, and go back home. Every phase has a step
limit. Grasps are checked by finger contact and by lifting, and placements by where the object
comes to rest. Failures come from the physics: a missed grasp, a slip, an object that tips over.

Install (Linux): ``pip install -e ".[sim]"`` then ``pip install --no-deps robosuite==1.5.2``.
Rendering needs ``MUJOCO_GL=egl`` (GPU) or ``MUJOCO_GL=osmesa`` (CPU); runs without video need neither.
"""

from __future__ import annotations

import math

import numpy as np
from robosuite.controllers import load_composite_controller_config
from robosuite.environments.manipulation.manipulation_env import ManipulationEnv
from robosuite.models.arenas import TableArena
from robosuite.models.objects import BoxObject, CylinderObject
from robosuite.models.tasks import ManipulationTask
from robosuite.utils.mjcf_utils import array_to_string, find_elements
from scipy.spatial.transform import Rotation

from ..actions import PICK_PLACE, Action
from ..scene import RGBA, TABLE_Z, Scene, Workspace, ZoneSpec, sample_free_spot
from .base import ObjectState, SkillResult, World, WorldState

TABLE_SIZE = (0.8, 0.8, 0.05)
POS_SCALE, ROT_SCALE = 0.05, 0.5  # OSC_POSE output_max for Kinova3 (metres, radians per control step)
GRIP_OPEN, GRIP_RELEASE, GRIP_CLOSED = -1.0, -0.4, 1.0  # Robotiq 2F-85 levels; the level moves 0.2 per step


def _lookat_quat(pos, target, up=(0.0, 0.0, 1.0)) -> np.ndarray:
    """MuJoCo camera quaternion (w, x, y, z) for a camera at ``pos`` looking at ``target``."""
    pos, target, up = (np.asarray(v, dtype=float) for v in (pos, target, up))
    z = pos - target
    z /= np.linalg.norm(z)  # MuJoCo cameras look along their -z axis
    x = np.cross(up, z)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    qx, qy, qz, qw = Rotation.from_matrix(np.stack([x, y, z], axis=1)).as_quat()
    return np.array([qw, qx, qy, qz])


def _rotz(theta: float) -> np.ndarray:
    c, s = math.cos(theta), math.sin(theta)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def _wrap(angle: float, period: float) -> float:
    """``angle`` shifted by whole periods into [-period/2, period/2)."""
    return (angle + period / 2) % period - period / 2


CAMERAS = {
    "demo": ((1.04, -1.13, 1.69), (-0.22, 0.0, 1.0), (0.0, 0.0, 1.0)),  # front-right, whole arm and table
    "top": ((0.0, 0.0, 1.95), (0.0, 0.0, TABLE_Z), (1.0, 0.0, 0.0)),  # bird's eye, far side of the table up
}


class TabletopEnv(ManipulationEnv):
    """A table with coloured places (visual only) and graspable cubes and cylinders.

    Call ``set_scene(scene)`` and then ``reset()``: every reset rebuilds the model for that scene.
    """

    def __init__(self, robot: str = "Kinova3", render: bool = False, control_freq: int = 20, seed: int = 0):
        self.scene_spec: Scene | None = None
        self.obj_models: dict = {}
        self.obj_body_ids: dict = {}
        self.table_full_size = TABLE_SIZE
        self.table_offset = np.array((0.0, 0.0, TABLE_Z))
        super().__init__(
            robots=robot,
            controller_configs=load_composite_controller_config(controller=None, robot=robot),
            gripper_types="default",
            initialization_noise=None,
            use_camera_obs=False,
            has_renderer=False,
            has_offscreen_renderer=render,
            render_camera=None,
            control_freq=control_freq,
            lite_physics=True,
            horizon=10**8,
            ignore_done=True,
            hard_reset=True,
            renderer="mujoco",  # frees the old simulation on every hard reset
            seed=seed,
        )

    def set_scene(self, scene: Scene) -> None:
        self.scene_spec = scene

    def reward(self, action=None) -> float:
        return 0.0

    def _check_success(self) -> bool:
        return False

    def _load_model(self):
        super()._load_model()
        robot_model = self.robots[0].robot_model
        robot_model.set_base_xpos(robot_model.base_xpos_offset["table"](self.table_full_size[0]))
        arena = TableArena(table_full_size=self.table_full_size, table_friction=(1.0, 5e-3, 1e-4),
                           table_offset=self.table_offset)
        arena.set_origin([0, 0, 0])
        arena.table_visual.set("material", "table_mat")  # plain warm grey top: white and black places stand out
        tex = find_elements(root=arena.asset, tags="texture", attribs={"name": "textable"}, return_first=True)
        if tex is not None:
            tex.set("rgb1", "0.62 0.58 0.53")
            tex.set("rgb2", "0.62 0.58 0.53")
        for name, (pos, target, up) in CAMERAS.items():
            arena.set_camera(name, pos, _lookat_quat(pos, target, up))
        models = []
        self.obj_models = {}
        scene = self.scene_spec
        if scene is not None:
            for z in scene.zones:
                if z.kind == "tray":  # a dark rim tells trays from mats
                    rim = BoxObject(name=f"{z.id}_rim", size=[z.half + 0.008, z.half + 0.008, 0.0008],
                                    rgba=(0.22, 0.22, 0.24, 1.0), joints=None, obj_type="visual")
                    rim.get_obj().set("pos", array_to_string([z.x, z.y, TABLE_Z + 0.0010]))
                    models.append(rim)
                pad = BoxObject(name=z.id, size=[z.half, z.half, 0.001], rgba=RGBA[z.color], joints=None,
                                obj_type="visual")
                pad.get_obj().set("pos", array_to_string([z.x, z.y, TABLE_Z + 0.0015]))
                models.append(pad)
            for o in scene.objects:
                kw = dict(name=o.id, rgba=RGBA[o.color], density=500.0, friction=(1.2, 0.005, 0.0001))
                if o.shape == "cube":
                    m = BoxObject(size=[o.half_xy, o.half_xy, o.half_z], **kw)
                else:
                    m = CylinderObject(size=[o.half_xy, o.half_z], **kw)
                self.obj_models[o.id] = m
                models.append(m)
        self.model = ManipulationTask(mujoco_arena=arena, mujoco_robots=[r.robot_model for r in self.robots],
                                      mujoco_objects=models)

    def _setup_references(self):
        super()._setup_references()
        self.obj_body_ids = {oid: self.sim.model.body_name2id(m.root_body) for oid, m in self.obj_models.items()}

    def _reset_internal(self):
        super()._reset_internal()
        if self.scene_spec is None:
            return
        for o in self.scene_spec.objects:
            quat = [math.cos(o.yaw / 2), 0.0, 0.0, math.sin(o.yaw / 2)]
            self.sim.data.set_joint_qpos(self.obj_models[o.id].joints[0],
                                         np.array([o.x, o.y, TABLE_Z + o.half_z + 0.002, *quat]))


class RobosuiteWorld(World):
    name = "robosuite"

    def __init__(self, robot: str = "Kinova3", render: bool = False, camera: str | list[str] = "demo",
                 width: int = 640, height: int = 480, render_every: int = 2, control_freq: int = 20,
                 grasp_failure_rate: float = 0.0, max_speed: float = 0.015, debug: bool = False,
                 ws: Workspace | None = None):
        super().__init__()
        self.env = TabletopEnv(robot=robot, render=render, control_freq=control_freq)
        self.render_enabled = bool(render)
        self.cameras = [camera] if isinstance(camera, str) else list(camera)
        self.width, self.height = int(width), int(height)
        self.render_every = max(1, int(render_every))
        self.grasp_failure_rate = float(grasp_failure_rate)
        self.max_speed = float(max_speed)  # largest commanded move per control step (m)
        self.debug = debug
        self.ws = ws or Workspace()
        self.scene: Scene | None = None
        self.steps = 0
        self.rng = np.random.default_rng(0)

    # ------------------------------------------------------------------ simulator access

    @property
    def robot(self):
        return self.env.robots[0]

    @property
    def sim(self):
        return self.env.sim

    def _eef(self) -> tuple[np.ndarray, np.ndarray]:
        sid = self.robot.eef_site_id["right"]
        return np.array(self.sim.data.site_xpos[sid]), np.array(self.sim.data.site_xmat[sid]).reshape(3, 3)

    def _base_R(self) -> np.ndarray:
        return self.robot.composite_controller.get_controller_base_pose("right")[1]

    def _obj_pose(self, oid: str) -> tuple[np.ndarray, np.ndarray]:
        bid = self.env.obj_body_ids[oid]
        return np.array(self.sim.data.body_xpos[bid]), np.array(self.sim.data.body_xmat[bid]).reshape(3, 3)

    def _grasping(self, oid: str) -> bool:
        return bool(self.env._check_grasp(gripper=self.robot.gripper["right"], object_geoms=self.env.obj_models[oid]))

    def _finger_yaw(self) -> float:
        g = self.robot.gripper["right"]
        ids = [self.sim.model.geom_name2id(g.important_geoms[k][0]) for k in ("left_fingerpad", "right_fingerpad")]
        d = self.sim.data.geom_xpos[ids[0]] - self.sim.data.geom_xpos[ids[1]]
        return math.atan2(d[1], d[0])

    def _grip_level(self) -> float:
        return float(np.mean(self.robot.gripper["right"].current_action))

    # ------------------------------------------------------------------ low-level control

    def _step(self, dp=None, drot=None, grip: float = GRIP_OPEN) -> None:
        """One control step: move the gripper by ``dp`` (m) and ``drot`` (rad, axis-angle), both in the world frame."""
        Rb = self._base_R()
        arm = np.zeros(6)
        if dp is not None:
            arm[:3] = Rb.T @ np.asarray(dp) / POS_SCALE
        if drot is not None:
            arm[3:] = Rb.T @ np.asarray(drot) / ROT_SCALE
        diff = grip - self._grip_level()
        g = 0.0 if abs(diff) < 0.1 else math.copysign(1.0, diff)  # the Robotiq level moves 0.2 per step
        action = self.robot.create_action_vector({"right": np.clip(arm, -1, 1), "right_gripper": np.array([g])})
        self.env.step(action)
        self.steps += 1
        if self.frame_hook is not None and self.steps % self.render_every == 0:
            self._emit()

    def _move(self, pos, R, grip: float, max_steps: int = 150, tol: float = 0.006, rot_tol: float = 0.04,
              speed: float | None = None, name: str = "") -> bool:
        speed = speed or self.max_speed
        pos = np.asarray(pos, dtype=float)
        for _ in range(max_steps):
            p, Rc = self._eef()
            dp = pos - p
            err = Rotation.from_matrix(R @ Rc.T).as_rotvec()
            if np.linalg.norm(dp) < tol and np.linalg.norm(err) < rot_tol:
                return True
            step = 1.5 * dp
            n = np.linalg.norm(step)
            if n > speed:
                step *= speed / n
            rot = 1.0 * err
            rn = np.linalg.norm(rot)
            if rn > 0.12:
                rot *= 0.12 / rn
            self._step(step, rot, grip)
        if self.debug:
            p, Rc = self._eef()
            print(f"    [move {name}] not converged: pos err {np.linalg.norm(pos - p) * 1000:.1f} mm, "
                  f"rot err {np.linalg.norm(Rotation.from_matrix(R @ Rc.T).as_rotvec()):.3f} rad{self._diag()}")
        return False

    def _diag(self) -> str:
        """Debug text: arm joints near a limit, and arm contacts with anything but the objects it may touch."""
        m, d = self.sim.model, self.sim.data
        notes = []
        for name in self.robot.robot_joints:
            j = m.joint_name2id(name)
            if m.jnt_limited[j]:
                lo, hi = m.jnt_range[j]
                q = d.qpos[m.jnt_qposadr[j]]
                if min(q - lo, hi - q) < np.radians(5):
                    notes.append(f"{name} at {np.degrees(q):.0f} deg (limits {np.degrees(lo):.0f}..{np.degrees(hi):.0f})")
        for i in range(d.ncon):
            c = d.contact[i]
            a, b = m.geom_id2name(c.geom1) or "?", m.geom_id2name(c.geom2) or "?"
            if (a.startswith("robot0_") or b.startswith("robot0_")) and not (a.startswith("gripper0_")
                                                                              or b.startswith("gripper0_")):
                notes.append(f"contact {a} / {b}")
        return ("; " + ", ".join(notes)) if notes else ""

    def _hold(self, steps: int, grip: float) -> None:
        p, R = self._eef()
        for _ in range(steps):
            pc, Rc = self._eef()
            self._step(0.8 * (p - pc), Rotation.from_matrix(R @ Rc.T).as_rotvec(), grip)

    def _settle(self, steps: int = 10) -> None:
        grip = GRIP_OPEN if self._grip_level() < 0 else GRIP_CLOSED
        self._hold(steps, grip)

    def _go_home(self) -> bool:
        p, _ = self._eef()
        if p[2] < TABLE_Z + 0.15:
            self._move([p[0], p[1], TABLE_Z + 0.20], self.R_home, GRIP_OPEN, max_steps=60, tol=0.015, name="up")
        if self._move(self.p_home, self.R_home, GRIP_OPEN, max_steps=160, tol=0.012, name="home"):
            return True
        # From the far edge of the table the straight path back can stall: go round through a raised midpoint.
        p, _ = self._eef()
        via = 0.5 * (p + self.p_home)
        via[2] = max(p[2], self.p_home[2]) + 0.06
        self._move(via, self.R_home, GRIP_OPEN, max_steps=80, tol=0.02, name="via")
        return self._move(self.p_home, self.R_home, GRIP_OPEN, max_steps=120, tol=0.012, name="home, 2nd try")

    # ------------------------------------------------------------------ World interface

    def reset(self, scene: Scene, seed: int = 0) -> None:
        self.scene = scene
        self.rng = np.random.default_rng(seed)
        self.env.set_scene(scene)
        self.env.reset()
        self.steps = 0
        hook, self.frame_hook = self.frame_hook, None
        for _ in range(12):  # objects settle, fingers open
            self._step(None, None, GRIP_OPEN)
        self.frame_hook = hook
        p, R = self._eef()
        # home orientation: the gripper points straight down, keeping the start yaw of the hand
        z = np.array([0.0, 0.0, -1.0])
        col = 0 if np.linalg.norm(R[:2, 0]) >= np.linalg.norm(R[:2, 1]) else 1
        x = R[:, col] - z * (R[:, col] @ z)
        x /= np.linalg.norm(x)
        self.R_home = np.stack([x, np.cross(z, x), z], axis=1)
        self.p_home = np.array([p[0], p[1], max(p[2], TABLE_Z + 0.25)])
        self._move(self.p_home, self.R_home, GRIP_OPEN, max_steps=100, tol=0.01, name="home")
        self.finger_yaw_home = self._finger_yaw()
        self.steps = 0
        self._emit()

    def _object_state(self, oid: str) -> ObjectState:
        o = self.scene.object(oid)
        p, R = self._obj_pose(oid)
        lying = o.shape == "cylinder" and abs(R[2, 2]) < 0.5
        extent = o.half_xy if lying else o.half_z
        off_table = (p[2] < TABLE_Z - 0.03 or abs(p[0]) > TABLE_SIZE[0] / 2 + 0.01
                     or abs(p[1]) > TABLE_SIZE[1] / 2 + 0.01)
        held = not off_table and p[2] > TABLE_Z + extent + 0.02 and self._grasping(oid)
        zone = None
        if not off_table and not held and p[2] < TABLE_Z + 0.15:
            for zs in self.scene.zones:
                if zs.contains(p[0], p[1]):
                    zone = zs.id
                    break
        return ObjectState(float(p[0]), float(p[1]), float(p[2]), zone, held, off_table)

    def state(self) -> WorldState:
        objects = {o.id: self._object_state(o.id) for o in self.scene.objects}
        holding = next((k for k, s in objects.items() if s.held), None)
        return WorldState(objects, holding)

    def _free_slot(self, zone: ZoneSpec, moving: str) -> tuple[float, float] | None:
        occupied = []
        for o in self.scene.objects:
            if o.id == moving:
                continue
            p, _ = self._obj_pose(o.id)
            if zone.contains(p[0], p[1], margin=0.03):
                occupied.append((p[0], p[1]))
        for sx, sy in zone.slots():
            if all(math.hypot(sx - ox, sy - oy) >= 0.06 for ox, oy in occupied):
                return sx, sy
        return None

    def _grasp_yaw(self, o, R_obj: np.ndarray) -> float:
        """Rotation about the vertical that lines the fingers up with the object."""
        if o.shape == "cube":
            axis = R_obj[:, int(np.argmin(np.abs(R_obj[2, :])))]  # a horizontal edge direction
            return _wrap(math.atan2(axis[1], axis[0]) - self.finger_yaw_home, math.pi / 2)
        if abs(R_obj[2, 2]) < 0.5:  # a cylinder lying down: fingers across its axis
            axis = R_obj[:, 2]
            return _wrap(math.atan2(axis[1], axis[0]) + math.pi / 2 - self.finger_yaw_home, math.pi)
        return 0.0

    def execute(self, action: Action, drop: bool = False) -> SkillResult:
        if action.kind != PICK_PLACE:
            return SkillResult(True, "nothing to move")
        try:
            obj = self.scene.object(action.obj)
            zone = self.scene.zone(action.place)
        except KeyError as err:
            return SkillResult(False, f"unknown name {err}")
        if self._object_state(obj.id).fallen:
            return SkillResult(False, f"the {obj.display} is out of reach")
        start = self.steps
        ok, msg, info = self._pick_place(obj, zone, drop)
        if self.debug:
            print(f"  pick_place({obj.id}, {zone.id}): {'OK' if ok else 'FAIL'} - {msg} [{self.steps - start} steps]")
        return SkillResult(ok, msg, self.steps - start, info)

    def _where(self, oid: str) -> str:
        s = self._object_state(oid)
        if s.fallen:
            return "fell off the table"
        if s.zone is not None:
            return f"is on the {self.scene.zone(s.zone).display}"
        return "is on the table"

    def _abort(self, obj, text: str, info: dict) -> tuple[bool, str, dict]:
        self._hold(8, GRIP_OPEN)
        self._go_home()
        self._settle(5)
        return False, f"{text}; the {obj.display} {self._where(obj.id)}", info

    def _pick_place(self, obj, zone: ZoneSpec, drop: bool) -> tuple[bool, str, dict]:
        info: dict = {"phase": "approach"}
        p_obj, R_obj = self._obj_pose(obj.id)
        lying = obj.shape == "cylinder" and abs(R_obj[2, 2]) < 0.5
        extent = obj.half_xy if lying else obj.half_z
        rest_h = max(p_obj[2] - TABLE_Z, extent)
        R_grasp = _rotz(self._grasp_yaw(obj, R_obj)) @ self.R_home
        xy = p_obj[:2].copy()
        if self.grasp_failure_rate and self.rng.random() < self.grasp_failure_rate:
            a = self.rng.uniform(0, 2 * math.pi)  # simulated perception error
            xy += 0.035 * np.array([math.cos(a), math.sin(a)])
            info["injected_miss"] = True
        z_grasp = max(TABLE_Z + 0.012, p_obj[2] + extent - 0.032)
        z_above = max(z_grasp + 0.10, TABLE_Z + 0.16)

        self._move([*xy, z_above], R_grasp, GRIP_OPEN, max_steps=200, tol=0.008, name="above")
        p_obj, _ = self._obj_pose(obj.id)  # it may have been nudged
        if not info.get("injected_miss"):
            xy = p_obj[:2].copy()
        self._move([*xy, z_above], R_grasp, GRIP_OPEN, max_steps=40, tol=0.004, name="align")
        info["phase"] = "descend"
        self._move([*xy, z_grasp], R_grasp, GRIP_OPEN, max_steps=100, tol=0.004, speed=0.008, name="descend")
        info["phase"] = "close"
        self._hold(22, GRIP_CLOSED)
        info["phase"] = "lift"
        p_e, _ = self._eef()
        lift = 0.07 if drop else 0.10
        self._move([p_e[0], p_e[1], p_e[2] + lift], R_grasp, GRIP_CLOSED, max_steps=70, tol=0.008, name="lift")
        p_now, _ = self._obj_pose(obj.id)
        info["grasped"] = bool(self._grasping(obj.id) and p_now[2] > p_obj[2] + 0.03)
        if not info["grasped"]:
            return self._abort(obj, "the grasp failed", info)
        if drop:  # perturbation: the grasp slips during the lift
            info["phase"] = "slip"
            self._hold(10, GRIP_OPEN)
            self._settle(25)
            self._go_home()
            return False, f"the {obj.display} slipped out of the gripper and fell; it {self._where(obj.id)}", info

        info["phase"] = "carry"
        slot = self._free_slot(zone, obj.id)
        if slot is None:
            slot = (p_obj[0], p_obj[1])  # put it back where it was
            info["no_space"] = True
        p_e, _ = self._eef()
        offset = p_now - p_e  # object centre relative to the grip site
        z_carry = TABLE_Z + 0.22
        self._move([p_e[0], p_e[1], z_carry], R_grasp, GRIP_CLOSED, max_steps=60, tol=0.01, name="raise")
        target = np.array(slot) - offset[:2]
        self._move([*target, z_carry], R_grasp, GRIP_CLOSED, max_steps=220, tol=0.008, name="carry")
        if not self._grasping(obj.id):
            self._settle(25)
            return self._abort(obj, f"the {obj.display} fell out of the gripper while it was carried", info)
        info["phase"] = "lower"
        z_place = TABLE_Z + rest_h + 0.012 - offset[2]
        self._move([*target, z_place + 0.05], R_grasp, GRIP_CLOSED, max_steps=80, tol=0.006, name="lower")
        self._move([*target, z_place], R_grasp, GRIP_CLOSED, max_steps=80, tol=0.004, speed=0.006, name="place")
        info["phase"] = "release"
        self._hold(8, GRIP_RELEASE)
        p_e, _ = self._eef()
        self._move([p_e[0], p_e[1], p_e[2] + 0.10], R_grasp, GRIP_RELEASE, max_steps=60, tol=0.01, name="retreat")
        self._go_home()
        self._settle(8)
        info["phase"] = "check"
        s = self._object_state(obj.id)
        info["final"] = [round(s.x, 4), round(s.y, 4), round(s.z, 4)]
        if info.get("no_space"):
            return False, f"there is no free space left on the {zone.display}; the {obj.display} {self._where(obj.id)}", info
        if s.zone == zone.id:
            return True, f"the {obj.display} is now on the {zone.display}", info
        return False, f"the {obj.display} did not end up on the {zone.display}; it {self._where(obj.id)}", info

    def displace(self, obj_id: str) -> str:
        """A person picks ``obj_id`` up and puts it back on free table space."""
        obj = self.scene.object(obj_id)
        taken = []
        for o in self.scene.objects:
            if o.id != obj_id:
                p, _ = self._obj_pose(o.id)
                taken.append((float(p[0]), float(p[1])))
        x, y = sample_free_spot(self.rng, self.scene.zones, taken, obj.half_xy, self.ws)
        yaw = float(self.rng.uniform(0, math.pi / 2)) if obj.shape == "cube" else 0.0
        joint = self.env.obj_models[obj_id].joints[0]
        self.sim.data.set_joint_qpos(joint, np.array([x, y, TABLE_Z + obj.half_z + 0.002,
                                                      math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)]))
        self.sim.data.set_joint_qvel(joint, np.zeros(6))
        self.sim.forward()
        self._settle(10)
        self._emit()
        return f"a person moved the {obj.display} back onto the table"

    # ------------------------------------------------------------------ pictures

    def render(self) -> np.ndarray | None:
        if not self.render_enabled or self.scene is None:
            return None
        views = [self.sim.render(width=self.width, height=self.height, camera_name=c)[::-1] for c in self.cameras]
        return np.ascontiguousarray(np.concatenate(views, axis=1))

    def close(self) -> None:
        try:
            self.env.close()
        except Exception:  # closing twice or after a failed reset
            pass
