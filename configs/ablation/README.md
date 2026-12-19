# Ablation: what makes the asking decision work with Qwen3-8B

Six planners on the same 100 calibration and 100 test tasks (symbolic world, no physics), with the
corrected protocol: the planner's history holds only what was done, as in calibration. Run them all
in one job, one zip (about an hour on one H100), or one of them alone:

    CONFIG=configs/ablation bash hpc/run_here.sh
    CONFIG=configs/ablation/6-think-shuffle-report.yaml bash hpc/run_here.sh

| config | reasoning (propose, act, plan) | scoring | placed object moved back by a person |
|---|---|---|---|
| 1-think-shuffle | on | letter log-probs, averaged over 4 presentations (options rotated, scene shuffled) | not reported |
| 2-think | on | letter log-probs, one presentation | not reported |
| 3-shuffle | off | averaged over 4 presentations | not reported |
| 4-plain | off | one presentation (the first quick run, with the corrected protocol) | not reported |
| 5-think-verbal | on | probabilities the model writes as JSON | not reported |
| 6-think-shuffle-report | on | as 1 | reported in the history |

Configs 1–5 ran on 2026-12-19, before the history reported a moved object; they set
`episode.report_disturbances: false` so that they run the same way again. Without the report the planner
had to notice the move in the scene list by itself. configs/main.yaml uses the settings of config 6.
