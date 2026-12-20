import json
import os

import numpy as np

from ask_or_act.cli import main
from ask_or_act.report import _representatives, _settings_line, summarize, wilson
from ask_or_act.video import VideoRecorder

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_wilson_interval():
    lo, hi = wilson(8, 10)
    assert 0.44 < lo < 0.5 and 0.94 < hi < 0.97
    assert wilson(0, 0) != wilson(0, 0)  # NaN
    for n in range(1, 400):  # the interval always contains p, even at 0% and 100%
        assert wilson(n, n)[1] == 1.0 and wilson(0, n)[0] == 0.0
        for k in (1, n // 2, n - 1):
            lo, hi = wilson(k, n)
            assert lo <= k / n <= hi


def test_summarize_skips_errors():
    rec = {"success": True, "n_questions": 1, "n_unneeded_questions": 0, "n_wrong_actions": 0,
           "n_skill_failures": 0, "covered": True, "usage": {"calls": 4, "prompt_tokens": 100, "completion_tokens": 10},
           "seconds": 1.0}
    s = summarize([rec, dict(rec, success=False, n_questions=0), {"error": "boom"}])
    assert s["episodes"] == 2 and s["errors"] == 1 and s["success"] == 0.5 and s["help_rate"] == 0.5


def test_settings_line_reads_old_and_new_configs(tmp_path):
    (tmp_path / "config.yaml").write_text("llm:\n  scoring: logprob\nepisode:\n  max_steps: 12\n")
    old = _settings_line(str(tmp_path))  # a run from before these options: what that code did
    assert "dialogue in the planner's history: yes" in old and old.endswith("moved back reported: no")
    (tmp_path / "config.yaml").write_text(
        "llm:\n  scoring: logprob\n  think: [propose]\n  perm_k: 4\n  permute_scene: true\n"
        "episode:\n  dialogue_in_history: false\n  report_disturbances: true\n")
    line = _settings_line(str(tmp_path))
    assert line.startswith("Reasoning for: propose · scoring: logprob, averaged over 4 presentations")
    assert "dialogue in the planner's history: no" in line and line.endswith("moved back reported: yes")


def test_family_figure_compares_conformal_with_the_threshold_that_asks_as_often():
    help_rate = {"conformal@0.05": 0.93, "conformal@0.1": 0.70, "conformal@0.2": 0.59,
                 "threshold@0.5": 0.18, "threshold@0.7": 0.58, "threshold@0.9": 0.69, "never": 0.0, "always": 1.0}
    overall = {t: {"help_rate": h} for t, h in help_rate.items()}
    assert _representatives(list(help_rate), overall) == ["conformal@0.1", "threshold@0.9", "never", "always"]
    no_conformal = {t: v for t, v in overall.items() if not t.startswith("conformal")}
    assert _representatives(list(no_conformal), no_conformal)[0] == "threshold@0.7"  # the middle setting


def test_cli_tasks_and_run(tmp_path, capsys):
    assert main(["tasks", "--n", "8", "--family", "ambiguous"]) == 0
    assert "goal" in capsys.readouterr().out
    out = str(tmp_path / "smoke")
    assert main(["run", "-c", os.path.join(ROOT, "configs", "smoke.yaml"), "--set", "run.workers=1",
                 "--set", "tasks.calib=12", "--set", "tasks.test=8", "--out", out]) == 0
    assert os.path.exists(os.path.join(out, "figures", "success_vs_help.png"))
    assert main(["report", out]) == 0
    assert main(["check", "-c", os.path.join(ROOT, "configs", "smoke.yaml")]) == 0


def test_cli_demo_writes_video(tmp_path):
    out = str(tmp_path / "demo")
    assert main(["demo", "--family", "ambiguous", "--policy", "conformal@0.1", "--qhat", "0.6", "--fps", "4",
                 "--out", out]) == 0
    files = os.listdir(out)
    assert any(f.endswith(".mp4") for f in files) and any(f.endswith(".json") for f in files)
    rec = json.load(open(os.path.join(out, [f for f in files if f.endswith(".json")][0]), encoding="utf-8"))
    assert rec["policy"] == "conformal@0.1"


def test_demo_replays_a_test_episode_of_a_finished_run(tmp_path, monkeypatch):
    import ask_or_act.llm as llm_mod
    import ask_or_act.runner as runner_mod
    from ask_or_act.llm import CachedLLM, MockLLM

    def cached_mock(cfg, worker_id=0, out_dir=None):  # the test double is normally not cached
        m = MockLLM(seed=cfg.get("seed", 0) + 1000 * worker_id, **cfg["llm"].get("mock", {}))
        return CachedLLM(m, path=os.path.join(out_dir, "cache", f"llm_w{worker_id}.jsonl")) if out_dir else m

    monkeypatch.setattr(llm_mod, "make_llm", cached_mock)
    monkeypatch.setattr(runner_mod, "make_llm", cached_mock)
    smoke = os.path.join(ROOT, "configs", "smoke.yaml")
    out = str(tmp_path / "run")
    assert main(["run", "-c", smoke, "--set", "run.workers=1", "--set", "tasks.calib=12", "--set", "tasks.test=8",
                 "--out", out]) == 0
    runs = [json.loads(line) for line in open(os.path.join(out, "episodes", "conformal@0.1.jsonl"), encoding="utf-8")]
    pick = [r for r in runs if r["n_actions"] >= 2][:2]  # episodes that move objects
    assert pick
    cache_before = open(os.path.join(out, "cache", "llm_w0.jsonl"), encoding="utf-8").read()
    demo = str(tmp_path / "demo")
    assert main(["demo", "-c", smoke, "--set", "tasks.test=8", "--split", "test",
                 "--task", ",".join(r["task_id"] for r in pick), "--policy", "conformal@0.1",
                 "--results", out, "--replay", out, "--no-video", "--out", demo]) == 0
    for r in pick:
        again = json.load(open(os.path.join(demo, f"{r['task_id']}_conformal-0.1.json"), encoding="utf-8"))
        assert [s.get("action") for s in again["steps"]] == [s.get("action") for s in r["steps"]]
        assert again["success"] == r["success"]
        assert again["usage"]["calls"] > 0 and again["usage"]["cached"] == again["usage"]["calls"]  # all replayed
    assert open(os.path.join(out, "cache", "llm_w0.jsonl"), encoding="utf-8").read() == cache_before  # untouched
    assert main(["demo", "-c", smoke, "--split", "test", "--task", "test-multi-9999", "--qhat", "0.5",
                 "--no-video", "--out", demo]) == 2  # unknown task


def test_demo_captions_say_how_the_episode_ended():
    from types import SimpleNamespace

    from ask_or_act.cli import _ending

    feasible, impossible = SimpleNamespace(feasible=True), SimpleNamespace(feasible=False)
    assert _ending({"success": True, "terminated": "done"}, feasible) == "Task complete."
    assert _ending({"success": True, "terminated": "infeasible"}, impossible).startswith("Correct: this task cannot")
    assert _ending({"success": False, "terminated": "done"}, feasible) == (
        "Task not completed: the robot stopped before the goal was reached.")


def test_video_recorder(tmp_path):
    path = str(tmp_path / "v.mp4")
    rec = VideoRecorder(path, fps=5)
    rec.set_caption("Task: test", "Robot: hello")
    for i in range(6):
        rec.add(np.full((101, 99, 3), 20 * i, dtype=np.uint8))
    rec.close()
    assert os.path.getsize(path) > 0


def test_a_question_caption_fits_in_a_demo_frame(tmp_path):
    caption = ("Task: Put the red cube on the black mat, then put the cylinder on the pink mat.",
               'Robot: "I am not sure what you mean. Should I (A) put the green cylinder on the pink mat, or (B) put '
               'the orange cylinder on the pink mat?"',
               'Person: "B."',
               "Why: green cylinder -> pink mat 62%, orange cylinder -> pink mat 38%. 2 options in the 90% set, so ask.")
    frame = np.zeros((480, 640, 3), dtype=np.uint8)  # the size of a rendered robot frame
    fits = VideoRecorder(str(tmp_path / "a.mp4"), fps=5)
    fits.set_caption(*caption)
    fits.add(frame)
    fits.close()
    assert fits.cut_frames == 0
    short = VideoRecorder(str(tmp_path / "b.mp4"), fps=5, max_lines=4)
    short.set_caption(*caption)
    short.add(frame)
    short.close()
    assert short.cut_frames == 1
