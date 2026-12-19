#!/usr/bin/env bash
#SBATCH --job-name=ask-or-act-demo
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out
# (SLURM does not create logs/: it comes with the code, and hpc/setup_env.sh makes it too)
##SBATCH --partition=gpu
##SBATCH --account=your_account
#
# Records captioned demo videos (one per task family) with the real model and the MuJoCo robot,
# using the conformal threshold from a finished main run. Run it after hpc/run.sbatch.
#   sbatch hpc/demo.sbatch
#   RESULTS=results/main POLICY=conformal@0.1 sbatch hpc/demo.sbatch
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
mkdir -p logs
JOB=${SLURM_JOB_ID:-local}
MODEL=${MODEL:-Qwen/Qwen3-8B}
RESULTS=${RESULTS:-results/main}
POLICY=${POLICY:-conformal@0.1}
PORT=${PORT:-$((20000 + ${SLURM_JOB_ID:-0} % 20000))}
export HF_HOME=${HF_HOME:-$PWD/hf_cache}
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1}  # use the weights hpc/setup_env.sh downloaded; no internet needed
export MUJOCO_GL=${MUJOCO_GL:-egl}

# --host 127.0.0.1: the model server is not reachable from other machines on the cluster network
.venv-vllm/bin/vllm serve "$MODEL" --host 127.0.0.1 --port "$PORT" --max-model-len 8192 --max-logprobs 20 \
    --gpu-memory-utilization 0.90 ${VLLM_ARGS:-} > "logs/vllm-$JOB.log" 2>&1 &
VLLM_PID=$!
trap 'kill $VLLM_PID 2>/dev/null || true' EXIT

source .venv-sim/bin/activate
export ASK_OR_ACT_LLM_URL="http://127.0.0.1:$PORT/v1"
ask-or-act check -c configs/main.yaml --set llm.model="$MODEL" --set world.render=true --render "logs/frame-$JOB.png" --wait 2400
ask-or-act demo -c configs/main.yaml --set llm.model="$MODEL" --set world.render=true \
    --results "$RESULTS" --policy "$POLICY" --fps 10 --out "demo_videos_$JOB"
python - "$JOB" <<'PY'
import shutil, sys
print(shutil.make_archive(f"demo_videos_{sys.argv[1]}", "zip", f"demo_videos_{sys.argv[1]}"))
PY
