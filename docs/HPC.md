# Running the experiments on a GPU machine or a SLURM cluster

You need one NVIDIA GPU with about 22 GB free. A 24 GB GPU or larger is best (A10, L4, A5000, A6000, L40S, A100, H100). These steps work in an Open OnDemand shell (**Clusters → Shell Access**) or over SSH. There are two ways to start a run:

* **A GPU machine you log in to directly** (a lab or department GPU server, no SLURM): steps 1, 2, then [GPU machine without SLURM](#gpu-machine-without-slurm).
* **A SLURM cluster** (you submit jobs with `sbatch`): steps 1 to 7.

Check with your cluster's rules before running an open-weights language model (Qwen3-8B, served with vLLM) there.

## 1. Get the code onto the cluster

The simplest way is to upload a zip file:

1. On GitHub, open the repository, click **Code → Download ZIP**, and save `ask-or-act-main.zip`.
2. In OnDemand, open **Files → Home Directory** (or your project or scratch folder) and click **Upload** to upload the zip.
3. In the cluster shell:

```bash
unzip ask-or-act-main.zip && cd ask-or-act-main
```

If you already use git on the cluster, `git clone` works too.

## 2. One-time setup (20 to 40 minutes, on the login node or the GPU machine)

```bash
module avail python          # if the default python3 is older than 3.10, load a newer one:
module load python/3.11      # (the module name differs per cluster)
bash hpc/setup_env.sh
```

This creates `.venv-sim` (the experiment, MuJoCo and robosuite) and `.venv-vllm` (the model server). It then downloads the model weights, about 16 GB, into `./hf_cache`. All together it needs about 30 GB of disk space. If your home quota is small, run the script from a project or scratch folder, or set `HF_HOME=/path/with/space` before running it.

If the newest vLLM does not work with the cluster's GPU driver (the error mentions CUDA or the driver version), pin an older vLLM:

```bash
VLLM_SPEC="vllm==0.10.2" bash hpc/setup_env.sh
```

## GPU machine without SLURM

After the setup, one command starts a run in the background. You can close the browser or log out while it runs. It picks the GPU with the most free memory, and it stops with a message if no GPU has about 22 GB free.

```bash
CONFIG=configs/quick.yaml bash hpc/run_here.sh   # quick run without physics, about 1 hour
CONFIG=configs/ablation bash hpc/run_here.sh     # six planner settings without physics, one zip
bash hpc/run_here.sh                             # main run with MuJoCo physics, a few hours
bash hpc/run_here.sh hpc/demo.sbatch             # demo videos, after the main run
```

Each command prints the log file to follow (`tail -f logs/...`) and the command that stops the run. A stopped main run continues where it stopped when you start it again. `GPU=1 bash hpc/run_here.sh` chooses the GPU yourself (the numbers that `nvidia-smi` shows).

If two machines share your home folder, the setup made on one usually works on the other; `run_here.sh` tells you if it does not. Runs on different machines can share one folder: they write to different results folders and logs.

The results zip files are written in the project folder, as below.

## 3. Tell SLURM which GPU partition to use

```bash
sinfo -o "%P %G %l %D"       # partitions, their GPUs, time limits, node counts
```

Open `hpc/run.sbatch` and `hpc/demo.sbatch`. If your cluster requires a partition or an account, remove one `#` from the `##SBATCH --partition=...` line and fill in the GPU partition name, and do the same for the `--account` line.

## 4. Quick run first (about 1 hour, no physics)

```bash
CONFIG=configs/quick.yaml sbatch hpc/run.sbatch
squeue -u $USER              # is it running?
tail -f logs/ask-or-act-*.out
```

Always submit from the project folder (`ask-or-act-main`): the job finds its files from there.

This checks that the model server starts, that it returns log-probabilities, and that every policy runs. The job ends by writing `results_quick_<jobid>.zip` in the project folder.

For a GPU without bfloat16 support (V100, T4), add `VLLM_ARGS="--dtype half"` before `sbatch`.

### Ablation: which planner settings make asking work (about an hour on one H100, no physics)

```bash
CONFIG=configs/ablation sbatch hpc/run.sbatch        # or: CONFIG=configs/ablation bash hpc/run_here.sh
```

Six planners on the same tasks, one after another on one model server (see `configs/ablation/README.md`). The job writes one zip, `results_ablation_<jobid>.zip`. `CONFIG` may name any folder of configs, one config, or several configs separated by spaces.

A run resumes its results folder only when the settings match. If `results/<name>` holds a run with other settings, or one from an older version of the code, it is renamed to `results/<name>.prev-<time>` and the run starts fresh.

## 5. Main run (several hours, MuJoCo physics)

```bash
sbatch hpc/run.sbatch
```

It uses the planner settings the ablation chose (reasoning on, letter scores averaged over 4 presentations; see `configs/main.yaml`). If the job hits its time limit or is preempted, submit the same command again. Finished episodes are kept, and the run continues where it stopped. The job writes `results_main_<jobid>.zip`.

## 6. Demo videos (after the main run)

```bash
sbatch hpc/demo.sbatch
```

This records one captioned video per task family with the real model and the rendered robot, and writes `demo_videos_<jobid>.zip`. Rendering on the GPU uses `MUJOCO_GL=egl`. If EGL fails, set `MUJOCO_GL=osmesa` (software rendering, slower).

These tasks come from a separate demo pool, so the videos show whatever the model does on them, failures included. To film particular test episodes of the main run instead, name them and replay the run's saved model replies. The robot then makes the same decisions as in the run, and the physics follows the same seed:

```bash
DEMO_ARGS="--split test --task test-ambiguous-0000,test-perturbed-0000 --replay results/main" sbatch hpc/demo.sbatch
```

Each video comes with a JSON record of its episode; compare it with the run's record in `results/main/episodes/` to confirm the replay matched.

## 7. Bring the results back

In OnDemand, open **Files**, select the `results_*.zip` and `demo_videos_*.zip` files, and click **Download**. Then put them in your Downloads folder.

## What is in a results folder

| File | Contents |
|---|---|
| `summary.md`, `summary.csv`, `summary_by_family.csv` | success, help rate, questions, wrong actions, coverage, cost per policy |
| `figures/` | success vs. help rate, coverage vs. target, success by task family |
| `qhat.json`, `calibration.jsonl` | conformal calibration |
| `episodes/<policy>.jsonl` | every step of every episode: options, probabilities, prediction set, question and answer, action, result |
| `config.yaml`, `environment.json`, `tasks_test.jsonl` | what was run, on which versions, on which tasks |
| `logs/` | the job log and the vLLM server log |

## Troubleshooting

* **The model server stops with `Engine core initialization failed`.** The real cause is further up in `logs/vllm-*.log` (`grep -nE "[A-Za-z]+(Error|Exception): " logs/vllm-*.log`). vLLM compiles small C helpers when it starts, so it needs a working C compiler. The jobs check this first, and they fix a common case themselves: a cluster gcc module that cannot find its own runtime files (`cannot find crtbeginS.o`, `cannot find -lgcc`). If the job says the compiler cannot build a shared library, load a complete compiler first (`module avail gcc`, then for example `module load gcc/13.1.0`), or point `CC` to one.
* **The check says there are no log-probabilities.** The server ignored `logprobs`. Make sure the server is vLLM, or run with `--set llm.scoring=verbalized`, which asks the model for its probabilities as JSON (a weaker baseline).
* **`CUDA out of memory` in `logs/vllm-*.log`.** Lower `--max-model-len` to 4096 in the sbatch file, or use a smaller model (`MODEL=Qwen/Qwen3-4B`).
* **The job vanishes from `squeue` at once and writes no log.** SLURM could not open its log file. Make sure the `logs` folder exists in the project folder (`mkdir -p logs`), and that you submitted from the project folder.
* **The compute node has no internet.** That is fine: the jobs run offline (`HF_HUB_OFFLINE=1`) and use the weights that `hpc/setup_env.sh` downloaded on the login node. To try another model, download it first on the login node: `HF_HOME=$PWD/hf_cache .venv-vllm/bin/python -c "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen3-14B')"`.
* **The job is slow.** Each worker process runs its own MuJoCo simulation. Use more CPU cores per job (`--cpus-per-task`); the run uses all of them but two.
* **Updating the code while a run is going.** Wait until no run is going. The job scripts are read whole when they start, so replacing them cannot stop a run. But a run starts new worker processes for its test stage, and those load the Python code from disk, so an update in the middle would mix two versions in one run. A job started from an older copy of `hpc/run.sbatch` (before 2026-12-19) can stop silently after its long step if the file is replaced on a shared home folder: make its zip with `ask-or-act pack --dir results/<name> --zip results_<name>_<run id>.zip`.
