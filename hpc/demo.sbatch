#!/usr/bin/env bash
#SBATCH --job-name=ask-or-act-demo
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out
##SBATCH --partition=gpu
##SBATCH --account=your_account
#
# Records captioned demo videos (one per task family) with the real model and the MuJoCo robot,
# using the conformal threshold from a finished main run. Run it after the main experiment.
#   sbatch hpc/demo.sbatch                                  on a SLURM cluster
#   bash hpc/run_here.sh hpc/demo.sbatch                    on a GPU machine without SLURM
#   RESULTS=results/main POLICY=conformal@0.1 sbatch hpc/demo.sbatch
# DEMO_ARGS adds options to `ask-or-act demo`. To film chosen test episodes of the main run exactly as
# they happened (same model replies, same physics), name them and replay the run's saved replies:
#   DEMO_ARGS="--split test --task test-ambiguous-0000,test-perturbed-0000 --replay results/main" \
#       bash hpc/run_here.sh hpc/demo.sbatch
# The whole script is one { ... } block: bash reads all of it before running any of it, so replacing
# this file (an update in a shared home folder) cannot change or stop a run that has already started.
{
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
mkdir -p logs
JOB=${SLURM_JOB_ID:-${JOB:-$(hostname | cut -d. -f1)-$(date +%m%d-%H%M%S)}}
MODEL=${MODEL:-Qwen/Qwen3-8B}
CONFIG=${CONFIG:-configs/main.yaml}  # the planner settings; use the config that made RESULTS
RESULTS=${RESULTS:-results/main}
POLICY=${POLICY:-conformal@0.1}
PORT=${PORT:-$((20000 + ${SLURM_JOB_ID:-$RANDOM} % 20000))}
export HF_HOME=${HF_HOME:-$PWD/hf_cache}
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1}  # use the weights hpc/setup_env.sh downloaded; no internet needed
export MUJOCO_GL=${MUJOCO_GL:-egl}  # GPU rendering; if it fails, MUJOCO_GL=osmesa renders on the CPU

if [ ! -f "$RESULTS/qhat.json" ]; then
    echo "ERROR: $RESULTS/qhat.json not found. Run the main experiment first (hpc/run.sbatch)."
    exit 1
fi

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

source .venv-sim/bin/activate
export ASK_OR_ACT_LLM_URL="http://127.0.0.1:$PORT/v1"
ask-or-act check -c "$CONFIG" --set llm.model="$MODEL" --set world.render=true --render "logs/frame-$JOB.png" --wait 300
ask-or-act demo -c "$CONFIG" --set llm.model="$MODEL" --set world.render=true \
    --results "$RESULTS" --policy "$POLICY" --fps 10 --out "demo_videos_$JOB" ${DEMO_ARGS:-}
python - "$JOB" <<'PY'
import shutil, sys
print(shutil.make_archive(f"demo_videos_{sys.argv[1]}", "zip", f"demo_videos_{sys.argv[1]}"))
PY
exit
}
