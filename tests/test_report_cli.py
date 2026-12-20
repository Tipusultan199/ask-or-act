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


def test_video_recorder(tmp_path):
    path = str(tmp_path / "v.mp4")
    rec = VideoRecorder(path, fps=5)
    rec.set_caption("Task: test", "Robot: hello")
    for i in range(6):
        rec.add(np.full((101, 99, 3), 20 * i, dtype=np.uint8))
    rec.close()
    assert os.path.getsize(path) > 0
