#!/usr/bin/env bash
# Starts a job on a GPU machine that has no SLURM (a lab or department GPU server), in the background:
# you can close the browser or log out while it runs. It uses one GPU: the one with the most free memory.
#
#   bash hpc/run_here.sh                                     main experiment (configs/main.yaml), a few hours
#   CONFIG=configs/quick.yaml bash hpc/run_here.sh           quick run without physics, about an hour
#   bash hpc/run_here.sh hpc/demo.sbatch                     demo videos, after the main experiment
#   GPU=1 bash hpc/run_here.sh                               use GPU 1 (the numbers nvidia-smi shows)
# MODEL, VLLM_ARGS and WORKERS work as for hpc/run.sbatch.
# The whole script is one { ... } block: bash reads all of it before running any of it, so replacing
# this file (an update in a shared home folder) cannot change or stop a run that has already started.
{
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs
SCRIPT=${1:-hpc/run.sbatch}

if ! command -v nvidia-smi > /dev/null || ! nvidia-smi -L > /dev/null 2>&1; then
    echo "No NVIDIA GPU on $(hostname). Log in to a GPU machine; on a SLURM cluster, use: sbatch $SCRIPT"
    exit 1
fi
if [ ! -x .venv-vllm/bin/vllm ] || [ ! -f .venv-sim/bin/activate ]; then
    echo "Run the one-time setup first:  bash hpc/setup_env.sh"
    exit 1
fi
if ! .venv-sim/bin/python -c "import ask_or_act" 2> /dev/null; then
    echo "The setup in this folder does not work on $(hostname) (it may have been made on another machine)."
    echo "Make a separate copy of the code for this machine and run the setup there:  bash hpc/setup_env.sh"
    exit 1
fi

if [ -n "${CUDA_VISIBLE_DEVICES:-}" ]; then
    GPU=$CUDA_VISIBLE_DEVICES  # already chosen (by you, or by a SLURM session): keep it
    INFO="GPU $GPU (CUDA_VISIBLE_DEVICES)"
else
    # the GPU with the most free memory, or the one given as GPU=..., with its free and total memory in MiB
    WANT=${GPU:-}
    GPUS=$(nvidia-smi --query-gpu=index,memory.free,memory.total --format=csv,noheader,nounits)
    if [ -n "$WANT" ] && ! awk -F', *' -v want="$WANT" '$1 == want {found = 1} END {exit !found}' <<< "$GPUS"; then
        echo "There is no GPU $WANT on $(hostname). These are its GPUs:"
        nvidia-smi -L
        exit 1
    fi
    read -r GPU FREE TOTAL <<< "$(awk -F', *' -v want="$WANT" \
        '(want == "" || $1 == want) && $2 + 0 > best {best = $2 + 0; idx = $1; tot = $3 + 0}
         END {print (idx == "" ? "none" : idx), best + 0, tot + 0}' <<< "$GPUS")"
    if [ "$GPU" = none ] || [ "$FREE" -lt 22000 ]; then
        echo "No GPU with 22 GB free (the model needs about that much). Other people may be using the GPUs:"
        nvidia-smi
        exit 1
    fi
    UTIL=$(( FREE * 100 / TOTAL - 5 ))
    if [ "$UTIL" -gt 90 ]; then UTIL=90; fi
    GPU_UTIL=${GPU_UTIL:-$(printf '0.%02d' "$UTIL")}
    export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$GPU GPU_UTIL
    INFO="GPU $GPU ($FREE of $TOTAL MiB free)"
fi

# run outside SLURM even inside a SLURM session: this folder, our own run id
unset SLURM_JOB_ID SLURM_JOBID
export SLURM_SUBMIT_DIR=$PWD
JOB=${JOB:-$(hostname | cut -d. -f1)-$(date +%m%d-%H%M%S)}
export JOB
NAME=$(sed -n 's/^#SBATCH --job-name=//p' "$SCRIPT")
LOG=logs/${NAME:-job}-$JOB.out

if command -v setsid > /dev/null; then
    setsid nohup bash "$SCRIPT" > "$LOG" 2>&1 < /dev/null &
else
    nohup bash "$SCRIPT" > "$LOG" 2>&1 < /dev/null &
fi
PID=$!
echo "$PID" > "logs/${NAME:-job}-$JOB.pid"
echo "Started $SCRIPT (${CONFIG:-configs/main.yaml}) on $(hostname), $INFO, run id $JOB."
echo "Follow it:  tail -f $LOG      (Ctrl+C stops following; the run goes on)"
echo "Stop it:    kill -- -$PID"
exit
}
