"""Physics tests for the MuJoCo world. They need robosuite + MuJoCo, so they run in CI (Linux) and on
the cluster, not on a laptop without them:  MUJOCO_GL=osmesa pytest -m sim -s tests/sim

Pictures and a short video go to $ASK_OR_ACT_ARTIFACTS (default artifacts/sim) when rendering works.
"""

import json
import os
import time

import numpy as np
import pytest

pytestmark = pytest.mark.sim
pytest.importorskip("robosuite")

from ask_or_act.actions import pick_place  # noqa: E402
from ask_or_act.scene import TABLE_Z, Scene, Workspace  # noqa: E402
from ask_or_act.tasks import build_suite  # noqa: E402

ART = os.environ.get("ASK_OR_ACT_ARTIFACTS", "artifacts/sim")
RENDER = os.environ.get("MUJOCO_GL", "") in ("egl", "osmesa")
MIX = {"multi": 1.0}
SUITE = build_suite("demo", 24, MIX, seed=0)


@pytest.fixture(scope="module")
def world():
    from ask_or_act.world.robosuite_world import RobosuiteWorld

    w = RobosuiteWorld(render=RENDER, debug=True, width=480, height=360)
    yield w
    w.close()


def save(frame, name):
    from PIL import Image

    os.makedirs(ART, exist_ok=True)
    Image.fromarray(frame).save(os.path.join(ART, name))


def test_reset_matches_scene(world):
    task = SUITE[0]
    t0 = time.time()
    world.reset(task.scene, seed=0)
    dt = time.time() - t0
    st = world.state()
    for o in task.scene.objects:
        s = st.objects[o.id]
        assert abs(s.x - o.x) < 0.01 and abs(s.y - o.y) < 0.01, (o.id, s)
        assert s.zone is None and not s.held and not s.fallen
    p, R = world._eef()
    print(f"\nreset in {dt:.2f} s; home grip site at {np.round(p, 3)}; approach axis {np.round(R[:, 2], 2)}; "
          f"finger yaw {world.finger_yaw_home:.2f} rad")
    assert abs(R[2, 2] + 1) < 0.05, "gripper should point down at home"
    if RENDER:
        frame = world.render()
        assert frame is not None and frame.ndim == 3 and frame.std() > 5
        save(frame, "reset_demo.png")
        world.cameras = ["top"]
        save(world.render(), "reset_top.png")
        world.cameras = ["demo"]


def test_reachability(world):
    """The gripper reaches every corner of the workspace at grasp height, pointing down."""
    ws = Workspace()
    world.reset(Scene((), ()), seed=0)
    rows, homes = [], []
    for x in ws.x_range:
        for y in ws.y_range:
            for z in (TABLE_Z + 0.015, TABLE_Z + 0.12):
                world._move([x, y, z + 0.08], world.R_home, -1.0, max_steps=250, tol=0.005)
                world._move([x, y, z], world.R_home, -1.0, max_steps=150, tol=0.004)
                p, R = world._eef()
                err = float(np.linalg.norm(p - np.array([x, y, z])))
                tilt = float(np.degrees(np.arccos(np.clip(-R[2, 2], -1, 1))))
                rows.append((x, y, round(z - TABLE_Z, 3), round(err * 1000, 1), round(tilt, 1)))
                homes.append(world._go_home())
    print("\n(x, y, height above table, position error mm, tilt deg)")
    for r in rows:
        print("  ", r)
    print(f"back home within 12 mm: {sum(homes)}/{len(homes)}")
    assert max(r[3] for r in rows) < 15.0
    assert max(r[4] for r in rows) < 10.0


def test_pick_place_success_rate(world):
    """First step of many random tasks: the scripted skill should usually work."""
    from ask_or_act.video import VideoRecorder

    results = []
    for i, task in enumerate(SUITE[:16]):
        world.reset(task.scene, seed=i)
        obj, place = task.goal.placements[0]
        rec = None
        if RENDER and i < 3:
            os.makedirs(ART, exist_ok=True)
            rec = VideoRecorder(os.path.join(ART, f"pick_place_{i}.mp4"), fps=10)
            rec.set_caption(f"pick_place({obj}, {place})")
            world.frame_hook = rec.add
        t0 = time.time()
        res = world.execute(pick_place(obj, place))
        dt = time.time() - t0
        world.frame_hook = None
        if rec is not None:
            rec.close()
        if RENDER and not res.success:
            save(world.render(), f"fail_{i}_{obj}.png")
        results.append({"task": task.task_id, "obj": obj, "place": place, "success": res.success,
                        "message": res.message, "steps": res.sim_steps, "seconds": round(dt, 2),
                        "info": res.info})
    os.makedirs(ART, exist_ok=True)
    with open(os.path.join(ART, "pick_place_results.json"), "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=1)
    rate = sum(r["success"] for r in results) / len(results)
    print(f"\npick_place success {rate:.0%} over {len(results)}; "
          f"mean {np.mean([r['seconds'] for r in results]):.1f} s, {np.mean([r['steps'] for r in results]):.0f} steps")
    for r in results:
        print("  ", r["success"], r["obj"], "->", r["place"], "|", r["message"], "|", r["steps"], "steps")
    assert rate >= 0.75


def test_drop_and_displace(world):
    task = SUITE[1]
    world.reset(task.scene, seed=1)
    obj, place = task.goal.placements[0]
    res = world.execute(pick_place(obj, place), drop=True)
    s = world.state().objects[obj]
    print(f"\ndrop: {res.message}")
    assert not res.success and not s.held and s.zone != place
    res = world.execute(pick_place(obj, place))
    print(f"retry: {res.message}")
    assert res.success and world.state().objects[obj].zone == place
    text = world.displace(obj)
    s = world.state().objects[obj]
    print(f"displace: {text} -> zone {s.zone}")
    assert s.zone is None and not s.fallen


def test_mini_experiment(tmp_path):
    from ask_or_act.config import load_config
    from ask_or_act.runner import run_experiment

    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    cfg = load_config(os.path.join(root, "configs", "sim_smoke.yaml"), ["tasks.calib=3", "tasks.test=3"])
    out = str(tmp_path / "sim_smoke")
    run_experiment(cfg, out, workers=1)
    print(open(os.path.join(out, "summary.md"), encoding="utf-8").read())
    for tag in ("never", "conformal@0.2"):
        rows = [json.loads(x) for x in open(os.path.join(out, "episodes", f"{tag}.jsonl"), encoding="utf-8")]
        assert len(rows) == 3 and not any("error" in r for r in rows), rows
