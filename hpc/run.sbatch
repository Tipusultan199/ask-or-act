#!/usr/bin/env bash
#SBATCH --job-name=ask-or-act
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x-%j.out
# (SLURM does not create logs/: it comes with the code, and hpc/setup_env.sh makes it too)
# If your cluster needs them, remove one "#" from these lines and fill them in:
##SBATCH --partition=gpu
##SBATCH --account=your_account
#
# One experiment, start to finish:
#   1. starts a vLLM server for the model on this machine's GPU,
#   2. checks the setup (one physics skill, the server's log-probabilities, one planner step),
#   3. runs calibration and every asking policy on the test tasks, in parallel worker processes,
#   4. packs the results into results_<name>_<run id>.zip in this folder.
# CONFIG may list several configs (separated by spaces), or name a folder of them: they run one
# after another on the same model server and go into one zip, results_<folder>_<run id>.zip.
# A run that is stopped (time limit, preemption, reboot) resumes where it stopped: start it again.
#
# On a SLURM cluster:
#   sbatch hpc/run.sbatch                                  main experiment (configs/main.yaml)
#   CONFIG=configs/quick.yaml sbatch hpc/run.sbatch        quick run without physics
#   CONFIG=configs/ablation sbatch hpc/run.sbatch          every config in a folder, in order, one zip
#   MODEL=Qwen/Qwen3-14B sbatch hpc/run.sbatch             another model (download it first)
#   VLLM_ARGS="--dtype half" sbatch hpc/run.sbatch         older GPUs without bfloat16 (V100, T4)
# On a GPU machine without SLURM, start it with hpc/run_here.sh (same variables).
# The whole script is one { ... } block: bash reads all of it before running any of it, so replacing
# this file (an update in a shared home folder) cannot change or stop a run that has already started.
{
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
mkdir -p logs
JOB=${SLURM_JOB_ID:-${JOB:-$(hostname | cut -d. -f1)-$(date +%m%d-%H%M%S)}}
CONFIG=${CONFIG:-configs/main.yaml}
MODEL=${MODEL:-Qwen/Qwen3-8B}
PORT=${PORT:-$((20000 + ${SLURM_JOB_ID:-$RANDOM} % 20000))}
CPUS=${SLURM_CPUS_PER_TASK:-$(nproc)}
WORKERS_SET=${WORKERS:-}  # set by you: used for every config
WORKERS=${WORKERS:-$(( CPUS > 16 ? 14 : (CPUS > 3 ? CPUS - 2 : 1) ))}  # physics: about one worker per CPU
export HF_HOME=${HF_HOME:-$PWD/hf_cache}
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1}  # use the weights hpc/setup_env.sh downloaded; no internet needed
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export MUJOCO_GL=${MUJOCO_GL:-disable}  # the experiment does not render (hpc/demo.sbatch does), so no OpenGL needed

echo "run $JOB on $(hostname) at $(date): $CONFIG, model $MODEL, GPU ${CUDA_VISIBLE_DEVICES:-any}"
nvidia-smi --query-gpu=index,name,memory.used,memory.total,driver_version --format=csv || true

# vLLM (through Triton) compiles small C helpers when it starts, so it needs a working C compiler.
# Some cluster gcc modules cannot find their own runtime files (crtbeginS.o, libgcc): point them there.
CC_BIN=${CC:-gcc}
if command -v "$CC_BIN" > /dev/null && [ "$("$CC_BIN" -print-file-name=crtbeginS.o)" = crtbeginS.o ]; then
    CRT=$(find "$(dirname "$(dirname "$(command -v "$CC_BIN")")")/lib/gcc" -name crtbeginS.o 2> /dev/null | head -n 1 || true)
    if [ -n "$CRT" ]; then export LIBRARY_PATH="$(dirname "$CRT")${LIBRARY_PATH:+:$LIBRARY_PATH}"; fi
fi
printf 'int f(void) { return 1; }\n' > "logs/cc-test-$JOB.c"
if ! "$CC_BIN" -shared -fPIC "logs/cc-test-$JOB.c" -o "logs/cc-test-$JOB.so" 2> "logs/cc-test-$JOB.err"; then
    echo "ERROR: the C compiler ($CC_BIN) cannot build a shared library, and vLLM needs one. Its error:"
    head -n 5 "logs/cc-test-$JOB.err"
    exit 1
fi
rm -f "logs/cc-test-$JOB".*

# --host 127.0.0.1: the model server is not reachable from other machines on the cluster network
.venv-vllm/bin/vllm serve "$MODEL" --host 127.0.0.1 --port "$PORT" --max-model-len 8192 --max-logprobs 20 \
    --gpu-memory-utilization "${GPU_UTIL:-0.90}" ${VLLM_ARGS:-} > "logs/vllm-$JOB.log" 2>&1 &
VLLM_PID=$!
trap 'kill $VLLM_PID 2>/dev/null || true' EXIT

echo "loading the model (a few minutes; log: logs/vllm-$JOB.log)"
for _ in $(seq 480); do  # up to 40 minutes
    if ! kill -0 "$VLLM_PID" 2>/dev/null; then
        echo "ERROR: the model server stopped. The end of logs/vllm-$JOB.log:"
        tail -n 40 "logs/vllm-$JOB.log"
        exit 1
    fi
    if .venv-sim/bin/python -c "import sys, urllib.request; urllib.request.urlopen(sys.argv[1], timeout=5)" \
        "http://127.0.0.1:$PORT/v1/models" 2>/dev/null; then
        break
    fi
    sleep 5
done
echo "model server is up at $(date)"

source .venv-sim/bin/activate
export ASK_OR_ACT_LLM_URL="http://127.0.0.1:$PORT/v1"
if [ -d "$CONFIG" ]; then
    CONFIGS=("${CONFIG%/}"/*.yaml)
else
    read -r -d '' -a CONFIGS < <(printf '%s\0' "$CONFIG") || true  # split on spaces and line breaks
fi
echo "configs: ${CONFIGS[*]}"
ask-or-act check -c "${CONFIGS[0]}" --set llm.model="$MODEL" --wait 300
DIRS=()
FAILED=0
for C in "${CONFIGS[@]}"; do
    # this config's world, workers and results folder (defaults filled in)
    read -r WTYPE CWORKERS CDIR <<< "$(python -c "import sys; from ask_or_act.config import load_config, out_dir_for
c = load_config(sys.argv[1], ['llm.model=' + sys.argv[2]]); print(c['world']['type'], c['run']['workers'], out_dir_for(c))" "$C" "$MODEL")"
    # without physics the workers mostly wait for the model, so the config's (larger) number is used
    if [ -n "$WORKERS_SET" ]; then W=$WORKERS_SET; elif [ "${WTYPE:-}" = symbolic ]; then W=$CWORKERS; else W=$WORKERS; fi
    echo "== $C: ${WTYPE:-?} world, $W workers, results in ${CDIR:-?} ($(date))"
    if ask-or-act run -c "$C" --set llm.model="$MODEL" --workers "$W"; then
        DIRS+=(--dir "$CDIR")
    else
        FAILED=$((FAILED + 1))
        echo "WARNING: $C did not finish; going on with the next config"
        if [ -n "${CDIR:-}" ] && [ -d "$CDIR" ]; then DIRS+=(--dir "$CDIR"); fi
    fi
done
if [ "${#DIRS[@]}" -eq 0 ]; then
    echo "ERROR: no config produced results"
    exit 1
fi
if [ "${#CONFIGS[@]}" -eq 1 ]; then ZIP="results_$(basename "$CDIR")_${JOB}.zip"
else ZIP="results_$(basename "$(dirname "${CONFIGS[0]}")")_${JOB}.zip"; fi
ask-or-act pack "${DIRS[@]}" --zip "$ZIP" --extra "logs/vllm-$JOB.log" "logs/ask-or-act-$JOB.out"
echo "finished at $(date) ($FAILED of ${#CONFIGS[@]} configs did not finish). Download $ZIP"
[ "$FAILED" -eq 0 ]
exit
}
