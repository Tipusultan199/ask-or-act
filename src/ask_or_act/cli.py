"""Command line: ``ask-or-act run | report | tasks | demo | check``."""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sys
import time


def _add_config_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("-c", "--config", help="YAML config file (see configs/)")
    p.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE",
                   help="override a config value, e.g. --set llm.model=Qwen/Qwen3-8B (repeatable)")


def _config(args):
    from .config import load_config

    return load_config(args.config, args.overrides)


# ----------------------------------------------------------------------------- run / report


def cmd_run(args) -> int:
    from .config import out_dir_for
    from .runner import run_experiment

    cfg = _config(args)
    out_dir = out_dir_for(cfg, args.out)
    workers = args.workers or cfg["run"]["workers"]
    stages = tuple(s.strip() for s in args.stages.split(",") if s.strip())
    t0 = time.time()
    summary = run_experiment(cfg, out_dir, workers=workers, stages=stages, limit=args.limit)
    print(f"Finished in {(time.time() - t0) / 60:.1f} min. Results: {out_dir}")
    if "report" in summary:
        print(open(os.path.join(out_dir, "summary.md"), encoding="utf-8").read())
    return 0


def cmd_report(args) -> int:
    from .report import make_report

    info = make_report(args.out_dir)
    print(open(os.path.join(args.out_dir, "summary.md"), encoding="utf-8").read())
    for f in info["figures"]:
        print("figure:", f)
    return 0


def _check_planner_step(cfg, llm, task) -> bool:
    """One real planner step (propose + score) on a sample scene, with the run's settings."""
    from .planner import PlanContext, Usage
    from .prompts import describe_scene
    from .runner import make_planner
    from .world.symbolic import SymbolicWorld

    w = SymbolicWorld()
    w.reset(task.scene, 0)
    ctx = PlanContext(task.instruction, describe_scene(task.scene, w.state()), [], task.scene.object_ids,
                      task.scene.zone_ids)
    usage = Usage()
    t0 = time.time()
    so = make_planner(cfg, llm).options(ctx, usage)
    print(f'planner step on "{task.instruction}": options {[str(a) for a in so.options]}, '
          f"probabilities {({k: round(v, 3) for k, v in so.probs.items()})}; {usage.calls} calls, "
          f"{usage.completion_tokens} tokens written, {time.time() - t0:.1f} s")
    if usage.truncated or usage.think_retries:
        print(f"NOTE: {usage.truncated} reply cut off at the token limit, {usage.think_retries} asked again "
              "without reasoning (fine now and then; if it happens often, raise llm.think_max_tokens)")
    if not so.options:
        print("PLANNER CHECK FAILED: no options could be read from the model's answer")
        return False
    return True


# ----------------------------------------------------------------------------- tasks


def cmd_tasks(args) -> int:
    from .tasks import build_suite, task_to_dict

    cfg = _config(args)
    tasks = build_suite(args.split, args.n, cfg["tasks"]["mix"], cfg["seed"])
    if args.family:
        tasks = [t for t in tasks if t.family == args.family]
    for t in tasks:
        if args.json:
            print(json.dumps(task_to_dict(t)))
            continue
        print(f"{t.task_id}  [{t.template}]  {t.instruction}")
        print(f"    objects: {', '.join(t.scene.object_ids)}")
        print(f"    places:  {', '.join(t.scene.zone_ids)}")
        if t.feasible:
            for i, g in enumerate(t.goals):
                mark = "*" if i == t.true_goal else " "
                print(f"   {mark}goal {i}: " + ", ".join(f"{o} -> {z}" for o, z in g.placements))
        else:
            print(f"    infeasible: {t.note}")
        for p in t.perturbations:
            print(f"    perturbation: {p.kind} after pick {p.after}")
    return 0


# ----------------------------------------------------------------------------- demo


def _qhat_for(args, cfg, spec, world, planner) -> dict[float, float] | None:
    if spec.kind != "conformal":
        return None
    if args.qhat is not None:
        return {spec.param: args.qhat}
    if args.results:
        with open(os.path.join(args.results, "qhat.json"), encoding="utf-8") as fh:
            levels = json.load(fh)["levels"]
        return {float(k): v["qhat"] for k, v in levels.items()}
    from .conformal import conformal_quantile
    from .episode import EpisodeConfig, run_calibration_episode
    from .tasks import build_suite, episode_seed

    calib = build_suite("calib", args.calib, cfg["tasks"]["mix"], cfg["seed"])
    print(f"No --qhat or --results given: calibrating on {len(calib)} tasks first...", flush=True)
    ep = EpisodeConfig(**cfg["episode"])
    hook, world.frame_hook = world.frame_hook, None
    scores = [run_calibration_episode(t, world, planner, seed=episode_seed(t.task_id, "calib"), cfg=ep)["score"]
              for t in calib]
    world.frame_hook = hook
    q = conformal_quantile(scores, spec.param)
    print(f"q_hat at epsilon={spec.param:g}: {q:.3f}")
    return {spec.param: q}


def _short(action: str) -> str:
    m = re.match(r"pick_place\((\w+), (\w+)\)", action)
    return f"{m[1]} -> {m[2]}".replace("_", " ") if m else action.replace("()", "").replace("_", " ")


def _why(data: dict, spec, decision: str) -> str | None:
    """One short caption line with the scores behind the decision to act or ask."""
    probs, options, letters = data.get("probs"), data.get("options"), data.get("letters")
    if not probs or options is None or letters is None:
        return None
    names = {k: _short(a) for k, a in zip(letters, options)}
    if data.get("other"):
        names[data["other"]] = "none of these"

    def p(k):
        return probs.get(k, 0.0)

    pred = [k for k in (data.get("pred_set") or []) if k in names]
    shown = sorted(pred if spec.kind == "conformal" and pred else names, key=p, reverse=True)
    shown = shown[:3] if spec.kind == "conformal" else shown[:1]
    parts = [f"{names[k]} {100 * p(k):.0f}%" for k in shown]
    rest = 1.0 - sum(p(k) for k in shown)
    if rest >= 0.005:
        parts.append(f"rest {100 * rest:.0f}%")
    text = "Why: " + ", ".join(parts) + "."
    if spec.kind == "conformal":
        n = len(pred)
        text += f" {n} option{'s' if n != 1 else ''} in the {100 * (1 - spec.param):.0f}% set, so {decision}."
    elif spec.kind == "threshold":
        side = "above" if decision == "act" else "below"
        text += f" Top option is {side} the {100 * spec.param:.0f}% threshold, so {decision}."
    elif spec.kind == "never":
        text += " This robot never asks."
    return text


def _ending(data: dict, task) -> str:
    """The last caption of a demo video: whether the task was done, in words."""
    if data["success"]:
        return "Task complete." if task.feasible else "Correct: this task cannot be done here, so the robot said so."
    why = {"done": "the robot stopped before the goal was reached",
           "infeasible": "the robot said the task cannot be done, but it can",
           "max_steps": "the robot ran out of steps", "stuck": "too many questions in a row",
           "plan_ended": "the plan ended before the goal was reached"}
    return f"Task not completed: {why.get(data['terminated'], data['terminated'])}."


def cmd_demo(args) -> int:
    from .episode import EpisodeConfig, run_episode
    from .llm import make_llm
    from .policies import make_policy, parse_policy_specs
    from .runner import make_planner
    from .tasks import FAMILIES, build_suite, episode_seed
    from .video import VideoRecorder
    from .world import make_world

    cfg = _config(args)
    # a task's id fixes the task (it does not depend on the suite size), so a test task here is the
    # same task the experiment ran
    n = cfg["tasks"][args.split] if args.split in ("calib", "test") else args.pool
    suite = build_suite(args.split, n, cfg["tasks"]["mix"], cfg["seed"])
    if args.task:
        by_id = {t.task_id: t for t in suite}
        want = [w.strip() for w in args.task.split(",") if w.strip()]
        missing = [w for w in want if w not in by_id]
        if missing:
            print(f"no task {missing[0]!r}; try `ask-or-act tasks --split {args.split} --n {n}`", file=sys.stderr)
            return 2
        tasks = [by_id[w] for w in want]
    else:
        fams = [args.family] if args.family else list(FAMILIES)
        tasks = [next(t for t in suite if t.family == f) for f in fams if any(t.family == f for t in suite)]
    if args.results and args.split == "test":
        ran_path = os.path.join(args.results, "tasks_test.jsonl")
        if os.path.exists(ran_path):
            with open(ran_path, encoding="utf-8") as fh:
                ran = {d["task_id"]: d["instruction"] for d in map(json.loads, fh)}
            for t in tasks:
                if t.task_id in ran and ran[t.task_id] != t.instruction:
                    print(f"WARNING: {t.task_id} is not the task {ran_path} ran (other config or seed?)",
                          file=sys.stderr)
    spec = parse_policy_specs([args.policy])[0]
    out_dir = args.out
    os.makedirs(out_dir, exist_ok=True)
    world = make_world(cfg)
    llm = make_llm(cfg, worker_id=0, out_dir=out_dir)
    if args.replay:
        files = sorted(glob.glob(os.path.join(args.replay, "cache", "llm_w*.jsonl")))
        if not hasattr(llm, "preload"):
            print("WARNING: --replay needs the reply cache (llm.cache: true); the model is asked again",
                  file=sys.stderr)
        elif not files:
            print(f"WARNING: no saved model replies in {args.replay}/cache; the model is asked again",
                  file=sys.stderr)
        else:
            n_replies = sum(llm.preload(f) for f in files)
            print(f"replaying: {n_replies} model replies from {len(files)} files in {args.replay}/cache")
    planner = make_planner(cfg, llm)
    qhat = _qhat_for(args, cfg, spec, world, planner)
    policy = make_policy(spec, qhat)
    ep = EpisodeConfig(**cfg["episode"])
    hold = args.fps if cfg["world"]["type"] == "symbolic" else 1  # symbolic frames are snapshots
    rows = []
    for task in tasks:
        path = os.path.join(out_dir, f"{task.task_id}_{spec.tag.replace('@', '-')}.mp4")
        rec = VideoRecorder(path, fps=args.fps) if not args.no_video else None
        last = {"frame": None}
        state = {"lines": [f"Task: {task.instruction}"]}

        def on_frame(frame, rec=rec, last=last):
            first = last["frame"] is None
            last["frame"] = frame
            if rec is not None:  # hold the first frame so the task can be read before the robot moves
                rec.add(frame, repeat=max(hold, 2 * args.fps) if first else hold)

        def on_event(kind, data, rec=rec, last=last, state=state, task=task):
            head = f"Task: {task.instruction}"
            if kind == "question":
                state["lines"] = [head, f'Robot: "{data["question"]}"', f'Person: "{data["answer"]}"',
                                  _why(data, spec, "ask")]
                print(f"  robot asks: {data['question']}\n  person says: {data['answer']}")
            elif kind == "action":
                if data.get("asked"):
                    state["lines"] = [*state["lines"][:3], f"Robot: OK, I will {data['text']}."]
                else:
                    state["lines"] = [head, f"Robot: I will {data['text']}.", _why(data, spec, "act")]
                print(f"  robot acts: {data['action']}")
            elif kind == "result":
                state["lines"] = [head, ("Done: " if data["success"] else "Problem: ") + data["message"] + "."]
                if data.get("moved"):
                    state["lines"].append(f"Then {data['moved']}.")
                print(f"  result:     {data['message']}" + (f"; then {data['moved']}" if data.get("moved") else ""))
            elif kind == "end":
                state["lines"] = [head, _ending(data, task)]
            elif kind == "plan":
                state["lines"] = [head, "Plan: " + ", ".join(data["plan"])]
            if rec is not None:
                rec.set_caption(*state["lines"])
                stop = kind == "action" and data.get("action") in ("done()", "report_infeasible()")
                if (kind in ("question", "result", "end", "plan") or stop) and last["frame"] is not None:
                    long = kind in ("question", "end") or stop or (kind == "result" and data.get("moved"))
                    rec.add(last["frame"], repeat=int(args.fps * (2.5 if long else 1.2)))

        if rec is not None:
            rec.set_caption(*state["lines"])
        world.frame_hook = on_frame
        print(f"{task.task_id}: {task.instruction}")
        r = run_episode(task, world, planner, spec, policy, seed=episode_seed(task.task_id, spec.tag), cfg=ep,
                        on_event=on_event)
        world.frame_hook = None
        if rec is not None:
            rec.close()
            if rec.cut_frames:
                print(f"  WARNING: in {rec.cut_frames} frames the caption was longer than {rec.max_lines} lines "
                      "and was cut", file=sys.stderr)
        rows.append({k: r[k] for k in ("task_id", "family", "success", "terminated", "n_questions", "n_actions")})
        print(f"  -> success={r['success']} questions={r['n_questions']} actions={r['n_actions']}"
              + (f"  video: {path}" if rec is not None else ""))
        with open(os.path.join(out_dir, f"{task.task_id}_{spec.tag.replace('@', '-')}.json"), "w",
                  encoding="utf-8") as fh:
            json.dump(r, fh, indent=1)
    world.close()
    llm.close()
    return 0


# ----------------------------------------------------------------------------- check


def cmd_check(args) -> int:
    """Check the setup before a long run: packages, the world (one skill), and the LLM server."""
    from .actions import pick_place
    from .runner import environment_info
    from .tasks import build_suite
    from .world import make_world

    cfg = _config(args)
    print(json.dumps(environment_info(cfg), indent=2))
    ok = True
    task = next(t for t in build_suite("demo", 8, cfg["tasks"]["mix"], cfg["seed"]) if t.family == "multi")
    try:
        t0 = time.time()
        world = make_world(cfg)
        world.reset(task.scene, seed=0)
        print(f"world '{cfg['world']['type']}' reset in {time.time() - t0:.1f} s")
        if args.render:
            frame = world.render()
            if frame is not None:
                from PIL import Image

                Image.fromarray(frame).save(args.render)
                print(f"saved a frame to {args.render}")
        o, z = task.scene.objects[0], task.scene.zones[0]
        t0 = time.time()
        res = world.execute(pick_place(o.id, z.id))
        print(f"pick_place({o.id}, {z.id}): success={res.success} ({res.message}); "
              f"{res.sim_steps} control steps in {time.time() - t0:.1f} s")
        if not res.success:  # one physical failure can happen; the episode loop handles it
            print("WARNING: this one skill did not succeed (not an error by itself)")
        world.close()
    except Exception as err:  # report and continue to the LLM check
        ok = False
        print(f"WORLD CHECK FAILED: {err!r}")
    if cfg["llm"]["backend"] != "mock":
        from .llm import make_llm

        llm = make_llm(cfg, worker_id=0, out_dir=None)
        try:
            inner = getattr(llm, "inner", llm)
            if hasattr(inner, "wait_until_ready"):
                inner.wait_until_ready(timeout_s=args.wait)
            reply = llm.chat([{"role": "user", "content": "Answer with one letter. Which comes first in the "
                               "alphabet?\nA) cat\nB) dog\nAnswer:"}], max_tokens=1, logprobs=5, tag="check")
            print(f"LLM '{cfg['llm']['model']}' replied {reply.text!r} in {reply.seconds:.2f} s; "
                  f"first-token log-probs: {reply.top_logprobs}")
            if cfg["llm"]["scoring"] == "logprob" and not reply.top_logprobs:
                print("WARNING: no log-probabilities returned; set llm.scoring=verbalized or fix the server flags")
                ok = False
            ok = _check_planner_step(cfg, llm, task) and ok
        except Exception as err:
            ok = False
            print(f"LLM CHECK FAILED: {err!r}")
        finally:
            llm.close()
    print("CHECK PASSED" if ok else "CHECK FAILED")
    return 0 if ok else 1


# ----------------------------------------------------------------------------- pack


def cmd_pack(args) -> int:
    """Zip a results folder (without the raw per-worker parts and the model response cache)."""
    import zipfile

    from .config import out_dir_for

    out_dirs = args.dir or [out_dir_for(_config(args))]
    missing = [d for d in out_dirs if not os.path.isdir(d)]
    if missing:
        print(f"no results folder {', '.join(missing)}", file=sys.stderr)
        return 2
    names = [os.path.basename(os.path.normpath(d)) for d in out_dirs]
    dest = args.zip or f"results_{'+'.join(names)}.zip"
    with zipfile.ZipFile(dest, "w", zipfile.ZIP_DEFLATED) as z:
        for out_dir in out_dirs:
            base = os.path.dirname(os.path.normpath(out_dir))
            for root, dirs, files in os.walk(out_dir):
                dirs[:] = [d for d in dirs if d not in ("parts", "cache")]
                for f in files:
                    path = os.path.join(root, f)
                    z.write(path, os.path.relpath(path, base))
        for extra in args.extra:  # logs go next to the first folder's results
            if os.path.isfile(extra):
                z.write(extra, os.path.join(names[0], "logs", os.path.basename(extra)))
    print(f"packed {', '.join(out_dirs)} into {dest} ({os.path.getsize(dest) / 1e6:.1f} MB)")
    return 0


# ----------------------------------------------------------------------------- entry point


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="ask-or-act", description="A robot planner that knows when to ask.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("run", help="calibrate, run every policy on the test tasks, and write the report")
    _add_config_args(p)
    p.add_argument("--workers", type=int, help="parallel worker processes (default: run.workers)")
    p.add_argument("--stages", default="calibrate,test,report", help="comma list of calibrate,test,report")
    p.add_argument("--limit", type=int, help="use only the first N tasks of each split (quick check)")
    p.add_argument("--out", help="output folder (default: run.out_dir)")
    p.set_defaults(func=cmd_run)

    p = sub.add_parser("report", help="rebuild tables and figures for a results folder")
    p.add_argument("out_dir")
    p.set_defaults(func=cmd_report)

    p = sub.add_parser("tasks", help="print benchmark tasks")
    _add_config_args(p)
    p.add_argument("--split", default="test", choices=["calib", "test", "demo"])
    p.add_argument("--n", type=int, default=20)
    p.add_argument("--family", choices=["multi", "ambiguous", "perturbed", "infeasible"])
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_tasks)

    p = sub.add_parser("demo", help="run a few episodes and record videos with captions")
    _add_config_args(p)
    p.add_argument("--policy", default="conformal@0.1")
    p.add_argument("--task", help="task ids, comma-separated, from `ask-or-act tasks --split <split>`")
    p.add_argument("--split", default="demo", choices=["demo", "test", "calib"],
                   help="where --task (or the one task per family) comes from")
    p.add_argument("--replay", help="results folder whose saved model replies to reuse, so a test "
                   "episode of that run plays out the same way")
    p.add_argument("--family", choices=["multi", "ambiguous", "perturbed", "infeasible"])
    p.add_argument("--pool", type=int, default=20, help="size of the demo task pool")
    p.add_argument("--qhat", type=float, help="conformal threshold to use")
    p.add_argument("--results", help="results folder whose qhat.json to use")
    p.add_argument("--calib", type=int, default=20, help="calibration tasks if no q_hat is given")
    p.add_argument("--fps", type=int, default=20)
    p.add_argument("--no-video", action="store_true")
    p.add_argument("--out", default="artifacts/demo")
    p.set_defaults(func=cmd_demo)

    p = sub.add_parser("pack", help="zip a results folder to send or download")
    _add_config_args(p)
    p.add_argument("--dir", action="append", help="results folder (default: the config's run.out_dir); repeatable")
    p.add_argument("--zip", help="zip file to write (default: results_<name>.zip)")
    p.add_argument("--extra", nargs="*", default=[], help="log files to add")
    p.set_defaults(func=cmd_pack)

    p = sub.add_parser("check", help="check packages, the world and the LLM server before a long run")
    _add_config_args(p)
    p.add_argument("--render", help="save one rendered frame to this PNG")
    p.add_argument("--wait", type=float, default=900.0, help="seconds to wait for the LLM server")
    p.set_defaults(func=cmd_check)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
