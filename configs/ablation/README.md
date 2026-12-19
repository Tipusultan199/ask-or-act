# Ablation: what makes the asking decision work with Qwen3-8B

Five planners on the same 100 calibration and 100 test tasks (symbolic world, no physics), with the
corrected protocol: the planner's history holds only what was done, as in calibration. Run them all
in one job, one zip:

    CONFIG=configs/ablation bash hpc/run_here.sh

| config | reasoning (propose, act, plan) | scoring |
|---|---|---|
| 1-think-shuffle | on | letter log-probs, averaged over 4 presentations (options rotated, scene shuffled) |
| 2-think | on | letter log-probs, one presentation |
| 3-shuffle | off | averaged over 4 presentations |
| 4-plain | off | one presentation (the first quick run, with the corrected protocol) |
| 5-think-verbal | on | probabilities the model writes as JSON |
