#!/usr/bin/env bash
# One-time setup on the cluster. A login node is fine: this only downloads and installs.
#
# Creates two Python environments in this folder:
#   .venv-sim    the experiment code, MuJoCo and robosuite
#   .venv-vllm   the vLLM model server (kept apart because it pins its own torch and numpy)
# and downloads the model weights into $HF_HOME (default: ./hf_cache, about 16 GB for Qwen3-8B).
#
# Usage:   bash hpc/setup_env.sh
#          PYTHON=python3.11 bash hpc/setup_env.sh        # choose the Python (3.10 or newer)
#          MODEL=Qwen/Qwen3-14B bash hpc/setup_env.sh      # another model
#          VLLM_SPEC="vllm==0.11.0" bash hpc/setup_env.sh  # pin vLLM if the newest one needs a newer driver
# The whole script is one { ... } block: bash reads all of it before running any of it, so replacing
# this file (an update in a shared home folder) cannot change or stop a run that has already started.
{
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs  # SLURM writes the job logs here and does not create the folder itself
PYTHON=${PYTHON:-python3}
MODEL=${MODEL:-Qwen/Qwen3-8B}
export HF_HOME=${HF_HOME:-$PWD/hf_cache}
export PIP_NO_CACHE_DIR=1  # no extra copy of torch and CUDA (several GB) in ~/.cache, which can fill a small home quota

"$PYTHON" -c 'import sys; assert sys.version_info >= (3, 10), "need Python 3.10+; try: module load python/3.11"'

echo "== 1/3 experiment environment (.venv-sim)"
"$PYTHON" -m venv .venv-sim
.venv-sim/bin/python -m pip install --quiet --upgrade pip
.venv-sim/bin/python -m pip install --quiet -e ".[sim]"
.venv-sim/bin/python -m pip install --quiet --no-deps robosuite==1.5.2
.venv-sim/bin/python -c "import mujoco, robosuite, ask_or_act; print('ok: mujoco', mujoco.__version__, '| robosuite', robosuite.__version__)"

echo "== 2/3 model server environment (.venv-vllm)"
"$PYTHON" -m venv .venv-vllm
.venv-vllm/bin/python -m pip install --quiet --upgrade pip
.venv-vllm/bin/python -m pip install --quiet "${VLLM_SPEC:-vllm}"
.venv-vllm/bin/python -c "import vllm; print('ok: vllm', vllm.__version__)"

echo "== 3/3 model weights ($MODEL into $HF_HOME)"
.venv-vllm/bin/python -c "from huggingface_hub import snapshot_download; print(snapshot_download('$MODEL'))"

echo
echo "Setup done. Next, a quick run (about 1 hour):"
echo "  on a GPU machine without SLURM:  CONFIG=configs/quick.yaml bash hpc/run_here.sh"
echo "  on a SLURM cluster:              CONFIG=configs/quick.yaml sbatch hpc/run.sbatch   (set the partition first)"
echo "See docs/HPC.md."
exit
}
