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
#   1. starts a vLLM server for the model on this node's GPU,
#   2. checks the setup (one physics skill, and that the server returns log-probabilities),
#   3. runs calibration and every asking policy on the test tasks, in parallel worker processes,
#   4. packs the results into results_<name>_<jobid>.zip in this folder.
# A run that is stopped (time limit, preemption) resumes where it stopped: submit it again.
#
#   sbatch hpc/run.sbatch                                  main experiment (configs/main.yaml)
#   CONFIG=configs/quick.yaml sbatch hpc/run.sbatch        quick run without physics
#   MODEL=Qwen/Qwen3-14B sbatch hpc/run.sbatch             another model (download it first)
#   VLLM_ARGS="--dtype half" sbatch hpc/run.sbatch         older GPUs without bfloat16 (V100, T4)
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
mkdir -p logs
JOB=${SLURM_JOB_ID:-local}
CONFIG=${CONFIG:-configs/main.yaml}
MODEL=${MODEL:-Qwen/Qwen3-8B}
PORT=${PORT:-$((20000 + ${SLURM_JOB_ID:-0} % 20000))}
WORKERS=${WORKERS:-$(( ${SLURM_CPUS_PER_TASK:-8} - 2 ))}
export HF_HOME=${HF_HOME:-$PWD/hf_cache}
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1}  # use the weights hpc/setup_env.sh downloaded; no internet needed
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export MUJOCO_GL=${MUJOCO_GL:-egl}

echo "job $JOB on $(hostname) at $(date): $CONFIG, model $MODEL, $WORKERS workers"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv || true

# --host 127.0.0.1: the model server is not reachable from other machines on the cluster network
.venv-vllm/bin/vllm serve "$MODEL" --host 127.0.0.1 --port "$PORT" --max-model-len 8192 --max-logprobs 20 \
    --gpu-memory-utilization 0.90 ${VLLM_ARGS:-} > "logs/vllm-$JOB.log" 2>&1 &
VLLM_PID=$!
trap 'kill $VLLM_PID 2>/dev/null || true' EXIT

source .venv-sim/bin/activate
export ASK_OR_ACT_LLM_URL="http://127.0.0.1:$PORT/v1"
ask-or-act check -c "$CONFIG" --set llm.model="$MODEL" --wait 2400
ask-or-act run -c "$CONFIG" --set llm.model="$MODEL" --workers "$WORKERS"
NAME=$(python -c "import sys, yaml; print(yaml.safe_load(open(sys.argv[1]))['name'])" "$CONFIG")
ask-or-act pack -c "$CONFIG" --set llm.model="$MODEL" --zip "results_${NAME}_${JOB}.zip" \
    --extra "logs/vllm-$JOB.log" "logs/ask-or-act-$JOB.out"
echo "finished at $(date). Download results_${NAME}_${JOB}.zip"
