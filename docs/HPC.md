# Running the experiments on a SLURM cluster

You need a cluster account with access to one GPU node. A 24 GB GPU or larger is best (A10, L4, A5000, A6000, L40S, A100, H100). These steps work in an Open OnDemand shell (**Clusters → Shell Access**) or over SSH.

**Before the first run,** ask research computing whether you may run an open-weights language model (Qwen3-8B, served with vLLM) on the cluster. Some universities want to know about this.

## 1. Get the code onto the cluster

The simplest way is to upload a zip file:

1. On GitHub, open the repository, click **Code → Download ZIP**, and save `ask-or-act-main.zip`.
2. In OnDemand, open **Files → Home Directory** (or your project or scratch folder) and click **Upload** to upload the zip.
3. In the cluster shell:

```bash
unzip ask-or-act-main.zip && cd ask-or-act-main
```

If you already use git on the cluster, `git clone` works too.

## 2. One-time setup (20 to 40 minutes, on the login node)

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

## 5. Main run (several hours, MuJoCo physics)

```bash
sbatch hpc/run.sbatch
```

If the job hits its time limit or is preempted, submit the same command again. Finished episodes are kept, and the run continues where it stopped. The job writes `results_main_<jobid>.zip`.

## 6. Demo videos (after the main run)

```bash
sbatch hpc/demo.sbatch
```

This records one captioned video per task family with the real model and the rendered robot, and writes `demo_videos_<jobid>.zip`. Rendering on the GPU uses `MUJOCO_GL=egl`. If EGL fails, set `MUJOCO_GL=osmesa` (software rendering, slower).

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

* **The check says there are no log-probabilities.** The server ignored `logprobs`. Make sure the server is vLLM, or run with `--set llm.scoring=verbalized`, which asks the model for its probabilities as JSON (a weaker baseline).
* **`CUDA out of memory` in `logs/vllm-*.log`.** Lower `--max-model-len` to 4096 in the sbatch file, or use a smaller model (`MODEL=Qwen/Qwen3-4B`).
* **The job vanishes from `squeue` at once and writes no log.** SLURM could not open its log file. Make sure the `logs` folder exists in the project folder (`mkdir -p logs`), and that you submitted from the project folder.
* **The compute node has no internet.** That is fine: the jobs run offline (`HF_HUB_OFFLINE=1`) and use the weights that `hpc/setup_env.sh` downloaded on the login node. To try another model, download it first on the login node: `HF_HOME=$PWD/hf_cache .venv-vllm/bin/python -c "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen3-14B')"`.
* **The job is slow.** Each worker process runs its own MuJoCo simulation. Use more CPU cores per job (`--cpus-per-task`); the run uses all of them but two.
