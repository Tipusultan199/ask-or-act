"""Summary tables (CSV + Markdown) and figures (PNG) for a finished run."""

from __future__ import annotations

import csv
import glob
import json
import math
import os

from .tasks import FAMILIES

INK, INK2, AXIS, GRID, NEUTRAL = "#191919", "#666666", "#bdbdbd", "#e8e8e8", "#7a7a7a"
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
# colour follows the policy (never its rank); bar order follows this list so adjacent bars stay distinct
POLICY_SLOTS = ["conformal", "threshold", "never", "self", "always", "open_loop"]
FAMILY_NAMES = {"multi": "Multi-step", "ambiguous": "Ambiguous", "perturbed": "Perturbed", "infeasible": "Infeasible"}
POLICY_NAMES = {
    "conformal": "Conformal (ours)",
    "threshold": "Threshold",
    "never": "Never ask",
    "self": "Model decides",
    "always": "Always ask",
    "open_loop": "Open loop",
}


def load_jsonl(path: str) -> list[dict]:
    rows = []
    if os.path.exists(path):
        with open(path, encoding="utf-8") as fh:
            rows = [json.loads(line) for line in fh if line.strip()]
    return rows


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    # At k == 0 or k == n, rounding can leave a bound just inside p (0.9999999999999999
    # instead of 1.0), which makes the error bars negative, so the interval must contain p.
    return max(0.0, min(p, centre - half)), min(1.0, max(p, centre + half))


def _mean(xs) -> float:
    xs = list(xs)
    return sum(xs) / len(xs) if xs else float("nan")


def summarize(records: list[dict]) -> dict:
    ok = [r for r in records if "error" not in r]
    n = len(ok)
    k = sum(r["success"] for r in ok)
    lo, hi = wilson(k, n)
    cov = [r["covered"] for r in ok if r.get("covered") is not None]
    return {
        "episodes": n,
        "errors": len(records) - n,
        "success": k / n if n else float("nan"),
        "success_lo": lo,
        "success_hi": hi,
        "help_rate": _mean(r["n_questions"] > 0 for r in ok),
        "questions_per_episode": _mean(r["n_questions"] for r in ok),
        "unneeded_questions_per_episode": _mean(r["n_unneeded_questions"] for r in ok),
        "wrong_actions_per_episode": _mean(r["n_wrong_actions"] for r in ok),
        "skill_failures_per_episode": _mean(r["n_skill_failures"] for r in ok),
        "coverage": _mean(cov) if cov else float("nan"),
        "llm_calls_per_episode": _mean(r["usage"]["calls"] for r in ok),
        "tokens_per_episode": _mean(r["usage"]["prompt_tokens"] + r["usage"]["completion_tokens"] for r in ok),
        "seconds_per_episode": _mean(r["seconds"] for r in ok),
    }


def _kind(tag: str) -> str:
    return tag.split("@")[0]


def _param(tag: str) -> float | None:
    return float(tag.split("@")[1]) if "@" in tag else None


def _sort_key(tag: str):
    kind = _kind(tag)
    slot = POLICY_SLOTS.index(kind) if kind in POLICY_SLOTS else len(POLICY_SLOTS)
    return slot, _param(tag) or 0.0


def _fmt(x: float, pct: bool = True) -> str:
    if x != x:  # NaN
        return "-"
    return f"{100 * x:.1f}" if pct else f"{x:.2f}"


def _settings_line(out_dir: str) -> str:
    """The planner settings of the run, from its saved config.yaml."""
    path = os.path.join(out_dir, "config.yaml")
    if not os.path.exists(path):
        return ""
    import yaml

    with open(path, encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh) or {}
    lc, ec = cfg.get("llm") or {}, cfg.get("episode") or {}
    think = ", ".join(lc.get("think") or []) or "none"
    k = int(lc.get("perm_k", 1) or 1)
    scoring = lc.get("scoring", "logprob")
    if k > 1:
        shuffled = "options rotated, scene shuffled" if lc.get("permute_scene") else "options rotated"
        scoring += f", averaged over {k} presentations ({shuffled})"
    # runs saved before these options existed always put the dialogue in the history, and never
    # reported a moved object
    dialogue = "yes" if ec.get("dialogue_in_history", True) else "no"
    moved = "yes" if ec.get("report_disturbances", False) else "no"
    return (f"Reasoning for: {think} · scoring: {scoring} · dialogue in the planner's history: {dialogue}"
            f" · objects a person moved back reported: {moved}")


def make_report(out_dir: str) -> dict:
    paths = sorted(glob.glob(os.path.join(out_dir, "episodes", "*.jsonl")))
    by_policy = {os.path.basename(p)[: -len(".jsonl")]: load_jsonl(p) for p in paths}
    tags = sorted(by_policy, key=_sort_key)
    overall = {t: summarize(by_policy[t]) for t in tags}
    family = {t: {f: summarize([r for r in by_policy[t] if r.get("family") == f]) for f in FAMILIES} for t in tags}

    os.makedirs(os.path.join(out_dir, "figures"), exist_ok=True)
    fields = list(next(iter(overall.values())).keys()) if overall else []
    with open(os.path.join(out_dir, "summary.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["policy", *fields])
        for t in tags:
            w.writerow([t, *[overall[t][f] for f in fields]])
    with open(os.path.join(out_dir, "summary_by_family.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["policy", "family", "episodes", "success", "help_rate", "questions_per_episode"])
        for t in tags:
            for f in FAMILIES:
                s = family[t][f]
                w.writerow([t, f, s["episodes"], s["success"], s["help_rate"], s["questions_per_episode"]])

    qhat = {}
    qpath = os.path.join(out_dir, "qhat.json")
    if os.path.exists(qpath):
        with open(qpath, encoding="utf-8") as fh:
            qhat = json.load(fh)
    env = {}
    epath = os.path.join(out_dir, "environment.json")
    if os.path.exists(epath):
        with open(epath, encoding="utf-8") as fh:
            env = json.load(fh)

    md = ["# Results", ""]
    if env:
        md += [f"World: **{env.get('world')}** · planner: **{env.get('llm_backend')}** "
               f"{env.get('llm_model') or ''}".rstrip(), ""]
    settings = _settings_line(out_dir)
    if settings:
        md += [settings, ""]
    if env:
        if env.get("llm_backend") == "mock":
            md += ["> These numbers come from the MockLLM test double, not a language model. They only show that "
                   "the pipeline works. Do not report them.", ""]
    md += ["| Policy | Episodes | Success % (95% CI) | Help % | Questions / ep | Unneeded Q / ep | Wrong actions / ep | Coverage % | LLM calls / ep |",
           "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for t in tags:
        s = overall[t]
        md.append(f"| {t} | {s['episodes']} | {_fmt(s['success'])} ({_fmt(s['success_lo'])}-{_fmt(s['success_hi'])}) | "
                  f"{_fmt(s['help_rate'])} | {_fmt(s['questions_per_episode'], False)} | "
                  f"{_fmt(s['unneeded_questions_per_episode'], False)} | {_fmt(s['wrong_actions_per_episode'], False)} | "
                  f"{_fmt(s['coverage'])} | {_fmt(s['llm_calls_per_episode'], False)} |")
    md += ["", "Success % by task family:", "",
           "| Policy | " + " | ".join(FAMILIES) + " |", "|---|" + "---:|" * len(FAMILIES)]
    for t in tags:
        md.append(f"| {t} | " + " | ".join(_fmt(family[t][f]["success"]) for f in FAMILIES) + " |")
    if qhat:
        md += ["", f"Conformal calibration on {qhat.get('n_calibration')} tasks:", "",
               "| epsilon | target coverage | q_hat | coverage on calibration set |", "|---:|---:|---:|---:|"]
        for eps, row in qhat.get("levels", {}).items():
            md.append(f"| {eps} | {100 * (1 - float(eps)):.0f}% | {row['qhat']:.6f} | {100 * row['calib_coverage']:.1f}% |")
    errors = sum(s["errors"] for s in overall.values())
    if errors:
        md += ["", f"{errors} episodes ended with an error and are excluded (see `episodes/*.jsonl`)."]
    with open(os.path.join(out_dir, "summary.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(md) + "\n")

    figures = []
    if overall:
        figures = _figures(out_dir, tags, overall, family, qhat)
    return {"policies": tags, "figures": figures, "errors": errors}


# ----------------------------------------------------------------------------- figures


def _style(ax) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.xaxis.label.set_color(INK2)
    ax.yaxis.label.set_color(INK2)


def _representatives(tags, overall) -> list[str]:
    """One setting per policy kind for the by-family figure: conformal@0.1 (else the middle setting),
    and the threshold that asks about as often as it, so the two are compared at equal help."""
    chosen = []
    for kind in POLICY_SLOTS:
        cands = [t for t in tags if _kind(t) == kind]
        if not cands:
            continue
        pick = "conformal@0.1" if kind == "conformal" and "conformal@0.1" in cands else cands[len(cands) // 2]
        ref = next((t for t in chosen if _kind(t) == "conformal"), None)
        if kind == "threshold" and ref is not None:
            pick = min(cands, key=lambda t: abs(overall[t]["help_rate"] - overall[ref]["help_rate"]))
        chosen.append(pick)
    return chosen


def _figures(out_dir, tags, overall, family, qhat) -> list[str]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.titlesize": 11, "axes.titlecolor": INK})
    files = []
    fig_dir = os.path.join(out_dir, "figures")

    # 1. success vs help: calibrated sweep vs threshold sweep, baselines as labelled grey points
    fig, ax = plt.subplots(figsize=(6.4, 4.4), dpi=150)
    for kind, color in (("threshold", SERIES[1]), ("conformal", SERIES[0])):
        sweep = sorted((t for t in tags if _kind(t) == kind), key=lambda t: overall[t]["help_rate"])
        if not sweep:
            continue
        xs = [100 * overall[t]["help_rate"] for t in sweep]
        ys = [100 * overall[t]["success"] for t in sweep]
        ax.plot(xs, ys, color=color, linewidth=2, marker="o", markersize=7, markeredgecolor="white",
                markeredgewidth=1.5, label=POLICY_NAMES[kind], zorder=3)
        for t, x, y in zip(sweep, xs, ys):
            if t in (sweep[0], sweep[-1]):  # label the two ends of each sweep: conformal above, threshold below
                sym = "\u03b5" if kind == "conformal" else "t"
                ax.annotate(f"{sym}={_param(t):g}", (x, y), textcoords="offset points",
                            xytext=(0, 9) if kind == "conformal" else (0, -15), ha="center", fontsize=8, color=INK2)
    markers = {"never": "o", "self": "^", "always": "s", "open_loop": "D"}  # baselines: grey, told apart by shape
    for kind, mk in markers.items():
        if kind in overall:
            x, y = 100 * overall[kind]["help_rate"], 100 * overall[kind]["success"]
            ax.scatter([x], [y], s=70, marker=mk, color=NEUTRAL, edgecolor="white", linewidth=1.5, zorder=4,
                       label=POLICY_NAMES[kind])
    ax.set_xlabel("Episodes in which the robot asked for help (%)")
    ax.set_ylabel("Task success (%)")
    ax.set_title("Success vs. how often the robot asks", loc="left")
    ax.set_xlim(-3, 103)
    ax.set_ylim(0, 103)
    _style(ax)
    ax.legend(frameon=False, fontsize=8.5, loc="lower right")
    fig.tight_layout()
    path = os.path.join(fig_dir, "success_vs_help.png")
    fig.savefig(path)
    plt.close(fig)
    files.append(path)

    # 2. coverage: empirical vs target, per epsilon
    conf = sorted((t for t in tags if _kind(t) == "conformal"), key=lambda t: -_param(t))
    if conf:
        fig, ax = plt.subplots(figsize=(4.8, 4.4), dpi=150)
        ax.plot([0, 100], [0, 100], linestyle="--", color=NEUTRAL, linewidth=1.2, zorder=1,
                label="Target: coverage = 1 \u2212 \u03b5")
        xs = [100 * (1 - _param(t)) for t in conf]
        ys, err_lo, err_hi = [], [], []
        for t in conf:
            recs = [r for r in overall_records(out_dir, t) if r.get("covered") is not None]
            k = sum(r["covered"] for r in recs)
            lo, hi = wilson(k, len(recs))
            p = k / len(recs) if recs else float("nan")
            ys.append(100 * p)
            err_lo.append(max(0.0, 100 * (p - lo)))
            err_hi.append(max(0.0, 100 * (hi - p)))
        ax.errorbar(xs, ys, yerr=[err_lo, err_hi], color=SERIES[0], linewidth=2, marker="o", markersize=7,
                    markeredgecolor="white", markeredgewidth=1.5, capsize=3, zorder=3,
                    label="Measured on test tasks (95% CI)")
        ax.set_xlabel("Target coverage 1 \u2212 \u03b5 (%)")
        ax.set_ylabel("Test tasks where every step was covered (%)")
        ax.set_title("Coverage on unseen test tasks", loc="left")
        finite = [v for v in [*xs, *(y - e for y, e in zip(ys, err_lo))] if v == v]
        lo_axis = 5 * math.floor((min(finite) - 2) / 5) if finite else 50
        ax.set_xlim(lo_axis, 100.5)
        ax.set_ylim(lo_axis, 100.5)
        _style(ax)
        ax.legend(frameon=False, fontsize=8.5, loc="upper left")
        fig.tight_layout()
        path = os.path.join(fig_dir, "coverage.png")
        fig.savefig(path)
        plt.close(fig)
        files.append(path)

    # 3. success by task family for one representative per policy kind
    chosen = _representatives(tags, overall)
    if chosen:
        import numpy as np

        fig, ax = plt.subplots(figsize=(7.6, 4.2), dpi=150)
        width = 0.8 / len(chosen)
        xs = np.arange(len(FAMILIES))
        for i, t in enumerate(chosen):
            vals = [100 * family[t][f]["success"] for f in FAMILIES]
            vals = [0 if v != v else v for v in vals]
            ax.bar(xs - 0.4 + width * (i + 0.5), vals, width=width, color=SERIES[POLICY_SLOTS.index(_kind(t))],
                   edgecolor="white", linewidth=1.5,
                   label=POLICY_NAMES[_kind(t)] + (f" ({t.split('@')[1]})" if "@" in t else ""))
        ax.set_xticks(xs)
        ax.set_xticklabels([FAMILY_NAMES[f] for f in FAMILIES])
        ax.set_ylabel("Task success (%)")
        ax.set_ylim(0, 105)
        ax.set_title("Success by task family", loc="left")
        _style(ax)
        ax.grid(False, axis="x")
        ax.legend(frameon=False, fontsize=8.5, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.1))
        fig.tight_layout()
        path = os.path.join(fig_dir, "success_by_family.png")
        fig.savefig(path)
        plt.close(fig)
        files.append(path)
    return files


def overall_records(out_dir: str, tag: str) -> list[dict]:
    return [r for r in load_jsonl(os.path.join(out_dir, "episodes", f"{tag}.jsonl")) if "error" not in r]
