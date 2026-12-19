import csv
import json
import os

import yaml

from ask_or_act.config import load_config
from ask_or_act.runner import PROTOCOL, run_experiment


def small_cfg(**over):
    cfg = load_config(None, ["tasks.calib=16", "tasks.test=8", "world.grasp_failure_rate=0.1",
                             "policies=[never, always, self, open_loop, threshold@0.7, conformal@0.2]"])
    cfg.update(over)
    return cfg


def test_end_to_end_and_resume(tmp_path):
    out = str(tmp_path / "run")
    summary = run_experiment(small_cfg(), out, workers=1)
    for name in ("config.yaml", "environment.json", "tasks_test.jsonl", "calibration.jsonl", "qhat.json",
                 "summary.csv", "summary_by_family.csv", "summary.md"):
        assert os.path.exists(os.path.join(out, name)), name
    rows = list(csv.DictReader(open(os.path.join(out, "summary.csv"), encoding="utf-8")))
    assert {r["policy"] for r in rows} == {"never", "always", "self", "open_loop", "threshold@0.7", "conformal@0.2"}
    assert all(int(r["episodes"]) == 8 for r in rows)
    assert len(summary["report"]["figures"]) == 3
    assert "MockLLM" in open(os.path.join(out, "summary.md"), encoding="utf-8").read()
    before = open(os.path.join(out, "episodes", "never.jsonl"), encoding="utf-8").read()
    run_experiment(small_cfg(), out, workers=1)  # resume: nothing new to do
    assert open(os.path.join(out, "episodes", "never.jsonl"), encoding="utf-8").read() == before
    q = json.load(open(os.path.join(out, "qhat.json"), encoding="utf-8"))
    assert q["n_calibration"] == 16 and "0.2" in q["levels"]


def test_two_workers_match_one(tmp_path):
    a = run_experiment(small_cfg(), str(tmp_path / "a"), workers=1, stages=("calibrate", "test"))
    b = run_experiment(small_cfg(), str(tmp_path / "b"), workers=2, stages=("calibrate", "test"))
    assert a["qhat"] == b["qhat"]  # episodes are seeded per task, so sharding changes nothing
    for tag in ("never", "conformal@0.2"):
        ra = [json.loads(x) for x in open(tmp_path / "a" / "episodes" / f"{tag}.jsonl", encoding="utf-8")]
        rb = [json.loads(x) for x in open(tmp_path / "b" / "episodes" / f"{tag}.jsonl", encoding="utf-8")]
        assert [(r["task_id"], r["success"], r["n_questions"]) for r in ra] == \
            [(r["task_id"], r["success"], r["n_questions"]) for r in rb]


def test_a_results_folder_from_other_settings_or_older_code_is_set_aside(tmp_path):
    out = str(tmp_path / "run")
    run_experiment(small_cfg(), out, workers=1, stages=("calibrate",))
    other = small_cfg()
    other["episode"]["report_disturbances"] = False
    run_experiment(other, out, workers=2, stages=("calibrate",))  # other settings: start fresh
    moved = [p for p in os.listdir(tmp_path) if p.startswith("run.prev-")]
    assert len(moved) == 1 and os.path.exists(tmp_path / moved[0] / "calibration.jsonl")
    saved = yaml.safe_load(open(os.path.join(out, "config.yaml"), encoding="utf-8"))
    assert saved["episode"]["report_disturbances"] is False and saved["protocol"] == PROTOCOL
    run_experiment(other, out, workers=1, stages=("calibrate",))  # same settings, other workers: resume
    assert len([p for p in os.listdir(tmp_path) if p.startswith("run.prev-")]) == 1
    old = tmp_path / "old"  # written by code from before PROTOCOL existed
    old.mkdir()
    (old / "config.yaml").write_text(yaml.safe_dump(small_cfg()), encoding="utf-8")
    run_experiment(small_cfg(), str(old), workers=1, stages=("calibrate",))
    assert any(p.startswith("old.prev-") for p in os.listdir(tmp_path))
