"""Run calibration and test episodes for every policy, split over worker processes.

Worker w always handles tasks w, w+N, w+2N, ... in every stage, so its response cache is reused
across calibration and all policies (the step-1 prompt of a task is the same for all of them).
Each worker appends to its own part file, so an interrupted run resumes where it stopped.
"""

from __future__ import annotations

import glob
import json
import multiprocessing as mp
import os
import platform
import sys
import time
import traceback

import yaml

from .conformal import conformal_quantile, empirical_coverage
from .episode import EpisodeConfig, run_calibration_episode, run_episode
from .llm import make_llm
from .planner import Planner
from .policies import PolicySpec, make_policy, parse_policy_specs
from .tasks import build_suite, episode_seed, task_to_dict
from .world import make_world


def make_planner(cfg: dict, llm) -> Planner:
    lc = cfg["llm"]
    return Planner(llm, scoring=lc["scoring"], max_options=lc["max_options"],
                   top_logprobs=lc["top_logprobs"], max_tokens=lc["max_tokens"], think=lc.get("think") or (),
                   think_max_tokens=lc.get("think_max_tokens", 3072), think_temperature=lc.get("think_temperature", 0.6),
                   perm_k=lc.get("perm_k", 1), permute_scene=lc.get("permute_scene", False))


def suites(cfg: dict):
    tc = cfg["tasks"]
    return (build_suite("calib", tc["calib"], tc["mix"], cfg["seed"]),
            build_suite("test", tc["test"], tc["mix"], cfg["seed"]))


def _read_jsonl(path: str) -> list[dict]:
    rows = []
    if os.path.exists(path):
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    try:
                        rows.append(json.loads(line))
                    except json.JSONDecodeError:
                        pass  # half-written line from an interrupted run
    return rows


def _part_path(out_dir: str, tag: str, wid: int) -> str:
    return os.path.join(out_dir, "parts", f"{tag}.w{wid:02d}.jsonl")


def _error_record(task, tag: str, err: BaseException) -> dict:
    return {"task_id": task.task_id, "family": task.family, "template": task.template, "policy": tag,
            "error": repr(err), "traceback": traceback.format_exc(limit=8)}


def _shard_job(args) -> dict:
    wid, n_workers, cfg, out_dir, mode, tasks, spec_tuples, qhat = args
    mine = tasks[wid::n_workers]
    specs = [PolicySpec(*s) for s in spec_tuples]
    tags = ["calibration"] if mode == "calib" else [s.tag for s in specs]
    seen = {tag: {r["task_id"] for r in _read_jsonl(_part_path(out_dir, tag, wid)) if "error" not in r} for tag in tags}
    todo = [(t, s) for t in mine for s in (specs or [None])
            if t.task_id not in seen["calibration" if s is None else s.tag]]
    if not todo:
        return {"wid": wid, "episodes": 0, "errors": 0}
    world = make_world(cfg)
    llm = make_llm(cfg, worker_id=wid, out_dir=out_dir)
    planner = make_planner(cfg, llm)
    ep = EpisodeConfig(**cfg["episode"])
    handles = {tag: open(_part_path(out_dir, tag, wid), "a", encoding="utf-8") for tag in tags}
    done = errors = 0
    t0 = time.time()
    try:
        for task, spec in todo:
            tag = "calibration" if spec is None else spec.tag
            try:
                if spec is None:
                    rec = run_calibration_episode(task, world, planner, seed=episode_seed(task.task_id, "calib"), cfg=ep)
                else:
                    rec = run_episode(task, world, planner, spec, make_policy(spec, qhat),
                                      seed=episode_seed(task.task_id, spec.tag), cfg=ep)
            except Exception as err:  # keep going: one bad episode must not end a long cluster job
                errors += 1
                rec = _error_record(task, tag, err)
                world.close()
                world = make_world(cfg)
            handles[tag].write(json.dumps(rec) + "\n")
            handles[tag].flush()
            done += 1
            if done % 10 == 0 or done == len(todo):
                rate = done / max(time.time() - t0, 1e-9)
                eta = (len(todo) - done) / max(rate, 1e-9) / 60
                print(f"[worker {wid}] {mode}: {done}/{len(todo)} episodes, {errors} errors, ~{eta:.1f} min left", flush=True)
    finally:
        for fh in handles.values():
            fh.close()
        world.close()
        llm.close()
    return {"wid": wid, "episodes": done, "errors": errors}


def _run_shards(cfg, out_dir, workers, mode, tasks, specs=None, qhat=None) -> list[dict]:
    os.makedirs(os.path.join(out_dir, "parts"), exist_ok=True)
    spec_tuples = [(s.kind, s.param) for s in (specs or [])]
    jobs = [(w, workers, cfg, out_dir, mode, tasks, spec_tuples, qhat) for w in range(workers)]
    if workers == 1:
        return [_shard_job(jobs[0])]
    ctx = mp.get_context("spawn")  # fresh interpreters: safe with OpenGL/EGL contexts and CUDA
    with ctx.Pool(processes=workers) as pool:
        return pool.map(_shard_job, jobs, chunksize=1)


def _merge(out_dir: str, tag: str, dest: str) -> list[dict]:
    rows = []
    for path in sorted(glob.glob(os.path.join(out_dir, "parts", f"{glob.escape(tag)}.w*.jsonl"))):
        rows.extend(_read_jsonl(path))
    best: dict[str, dict] = {}
    for r in rows:  # a successful retry replaces an earlier error record
        if r["task_id"] not in best or "error" in best[r["task_id"]]:
            best[r["task_id"]] = r
    rows = [best[k] for k in sorted(best)]
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    with open(dest, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    return rows


def calibrate_qhat(records: list[dict], epsilons: list[float]) -> dict:
    scores = [r["score"] for r in records if "error" not in r]
    table = {}
    for eps in sorted(set(epsilons)):
        q = conformal_quantile(scores, eps)
        table[f"{eps:g}"] = {"qhat": q, "calib_coverage": empirical_coverage(scores, q)}
    return {"n_calibration": len(scores), "n_errors": len(records) - len(scores), "levels": table}


def environment_info(cfg: dict) -> dict:
    info = {"python": sys.version.split()[0], "os": f"{platform.system()} {platform.machine()}",
            "world": cfg["world"]["type"], "llm_backend": cfg["llm"]["backend"], "llm_model": cfg["llm"].get("model")}
    for mod in ("numpy", "robosuite", "mujoco", "torch", "transformers", "vllm"):
        try:
            m = __import__(mod)
            info[mod] = getattr(m, "__version__", "?")
        except Exception:
            continue
    return info


# Bump when a code change makes earlier results incomparable, so that a results folder written by older
# code is set aside instead of resumed. 2 (2026-12-19): calibration follows the path a test episode takes.
PROTOCOL = 2


def _settings(cfg: dict) -> dict:
    """What decides a run's results: everything except where it writes and how many workers it uses."""
    return {k: v for k, v in cfg.items() if k not in ("run", "protocol")}


def set_aside_if_different(cfg: dict, out_dir: str) -> str | None:
    """A results folder is resumed only by a run with the same settings and code. Any other is renamed
    to <folder>.prev-<time>, so its episodes are never mixed with new ones. Returns the new name."""
    path = os.path.join(out_dir, "config.yaml")
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as fh:
        old = yaml.safe_load(fh) or {}
    if old.get("protocol") == PROTOCOL and _settings(old) == _settings(cfg):
        return None
    dest = f"{os.path.normpath(out_dir)}.prev-{time.strftime('%m%d-%H%M%S')}"
    os.rename(out_dir, dest)
    print(f"{out_dir} holds a run with other settings or from older code: moved it to {dest}", flush=True)
    return dest


def run_experiment(cfg: dict, out_dir: str, workers: int = 1, stages=("calibrate", "test", "report"),
                   limit: int | None = None) -> dict:
    runs = "calibrate" in stages or "test" in stages  # writes episodes (not only the report)
    if runs:
        set_aside_if_different(cfg, out_dir)
    os.makedirs(out_dir, exist_ok=True)
    calib, test = suites(cfg)
    if limit:
        calib, test = calib[:limit], test[:limit]
    if runs:
        with open(os.path.join(out_dir, "config.yaml"), "w", encoding="utf-8") as fh:
            yaml.safe_dump({**cfg, "protocol": PROTOCOL}, fh, sort_keys=False)
        with open(os.path.join(out_dir, "environment.json"), "w", encoding="utf-8") as fh:
            json.dump(environment_info(cfg), fh, indent=2)
        with open(os.path.join(out_dir, "tasks_test.jsonl"), "w", encoding="utf-8") as fh:
            for t in test:
                fh.write(json.dumps(task_to_dict(t)) + "\n")
    specs = parse_policy_specs(cfg["policies"])
    epsilons = [s.param for s in specs if s.kind == "conformal"]
    summary: dict = {"out_dir": out_dir}

    qpath = os.path.join(out_dir, "qhat.json")
    if "calibrate" in stages and epsilons:
        print(f"Calibration: {len(calib)} tasks on {workers} worker(s)", flush=True)
        _run_shards(cfg, out_dir, workers, "calib", calib)
        records = _merge(out_dir, "calibration", os.path.join(out_dir, "calibration.jsonl"))
        q = calibrate_qhat(records, epsilons)
        with open(qpath, "w", encoding="utf-8") as fh:
            json.dump(q, fh, indent=2)
        summary["qhat"] = q
    qhat = None
    if os.path.exists(qpath):
        with open(qpath, encoding="utf-8") as fh:
            qhat = {float(k): v["qhat"] for k, v in json.load(fh)["levels"].items()}

    if "test" in stages:
        missing = [e for e in epsilons if not qhat or e not in qhat]
        if missing:
            raise RuntimeError(f"no calibration for epsilon {missing}; run the calibrate stage first")
        print(f"Test: {len(test)} tasks x {len(specs)} policies on {workers} worker(s)", flush=True)
        _run_shards(cfg, out_dir, workers, "test", test, specs, qhat)
        for s in specs:
            _merge(out_dir, s.tag, os.path.join(out_dir, "episodes", f"{s.tag}.jsonl"))

    if "report" in stages:
        from .report import make_report

        summary["report"] = make_report(out_dir)
    return summary
