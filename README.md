# Ask-or-Act: a robot planner that knows when to ask

A language-model agent for long-horizon tabletop manipulation with a simulated **Kinova Gen3** arm. It acts when it is sure, asks the person when it is not, and recovers when a step fails. **Conformal prediction** decides when to ask, so the rate of wrong actions is bounded by a level you choose, instead of by a hand-tuned confidence threshold.

> Status: the code and the benchmark are complete and tested (unit tests, plus physics tests in CI). The large experiments with a real language model run on a GPU cluster, and their results will be added here when they finish. **No results are reported yet.**

## What it does

```
instruction ─► LLM proposes next steps ─► LLM scores them (token log-probs)
                    │                              │
                    │                  conformal prediction set at level 1-ε
                    │                    ┌─────────┴──────────┐
                    │              one action            several / none
                    │                  │                       │
                    │               ACT: pick_place      ASK: "Should I put the
                    │               in MuJoCo physics     red cube or the blue
                    │                  │                  cube on the tray?"
                    └──── observe the new scene ◄──────────────┘
                          (closed loop: failed grasps and objects moved
                           by a person are noticed and fixed)
```

* **Planner.** Any chat LLM. It is served by vLLM on a GPU node, or run in-process with transformers. Each step has two calls: *propose* (up to 4 candidate next actions, optionally using the model's reasoning mode), and *score*, where the probabilities of the option letters are read from the first-token log-probabilities, as in KnowNo (Ren et al., CoRL 2023). Instruction-tuned models put almost all of that probability on one letter, so the score can be averaged over several presentations of the same step, with the options rotated and the scene listed in another order. A choice that follows the listing order instead of the instruction then shows up as uncertainty.
* **When to ask.** Split conformal prediction is calibrated on held-out tasks. When the prediction set holds one action, the robot acts. When it holds several, the robot asks a multiple-choice question. When it holds only "none of these", the robot asks an open question. Calibration follows the path a test episode takes while its prediction sets are right, and the planner's prompt holds what was done but not the questions and answers. Calibration and test prompts therefore match, which the coverage guarantee needs (a unit test checks this exactly).
* **Feedback.** After each action the planner's history says whether it succeeded. When a person moves a placed object back, the next line says so, as a camera check after each action would (`episode.report_disturbances`). The scene list in the prompt always shows where every object is.
* **Robot.** robosuite 1.5 / MuJoCo with a Kinova Gen3 and a Robotiq 2F-85 gripper. `pick_place(object, place)` is a scripted operational-space skill: it aligns the gripper to the object, checks the grasp by finger contact and by lifting, and checks where the object comes to rest.
* **Simulated user.** Knows the hidden goal, and answers questions the way a person would. It never sees the robot's internals.

## The benchmark

Four task families are generated from templates over random scenes. The scenes have 3–5 cubes and cylinders (6 colours, 2 sizes) and 2–3 coloured trays and mats.

| Family | Example | What it tests |
|---|---|---|
| multi-step | "Sort the objects: cubes on the white tray, cylinders on the black mat." | long-horizon planning |
| ambiguous | "Put the cube on the pink tray." (two cubes on the table) | knowing when to ask |
| perturbed | a grasp slips, or a person moves a placed object back | closed-loop recovery |
| infeasible | "Put the purple cylinder on the teal mat." (there is none) | refusing safely |

Calibration and test tasks are disjoint and fully reproducible from a seed.

The policies compared are:
* `never`: always act on the top option.
* `always`: ask at every step.
* `threshold@t`: ask if the top probability is below t.
* `conformal@ε`: ours.
* `self`: the model decides on its own whether to ask.
* `open_loop`: plan once and never look again.

The metrics are:
* task success, with Wilson 95% intervals;
* how often the robot asks, and how many of its questions were not needed;
* wrong actions;
* empirical coverage against the 1−ε target;
* model calls and tokens.

## Quick start (laptop, no GPU)

```bash
pip install -e ".[dev]"
pytest -m "not sim"                        # unit tests
ask-or-act run -c configs/smoke.yaml       # whole pipeline with a test-double model (numbers are NOT results)
ask-or-act tasks --split test --n 10       # look at benchmark tasks
```

## Physics (Linux)

```bash
pip install -e ".[sim]" && pip install --no-deps robosuite==1.5.2
MUJOCO_GL=egl ask-or-act check -c configs/sim_smoke.yaml --set world.render=true --render frame.png
MUJOCO_GL=egl pytest -m sim -s tests/sim
```

## Full experiment (GPU cluster, SLURM)

See [docs/HPC.md](docs/HPC.md). One script sets up two environments: the robot and experiment code in one, and vLLM in the other. One job starts the model server, checks the setup, runs calibration and all policies in parallel, and packs the results into a zip. It runs on a SLURM cluster (`sbatch hpc/run.sbatch`) or on a GPU machine without one (`bash hpc/run_here.sh`).

## Layout

```
src/ask_or_act/
  planner.py, prompts.py     LLM planning: propose, score, act, plan
  conformal.py, policies.py  calibration and asking policies
  episode.py, runner.py      closed-loop episodes; sharded, resumable experiments
  tasks.py, scene.py         the benchmark (task families, random layouts)
  oracle.py, human.py        ground truth and the simulated user (never shown to the planner)
  world/                     symbolic world (fast, for tests) and the MuJoCo world (robosuite)
  llm/                       vLLM / OpenAI-compatible client, transformers, response cache, test double
  report.py, video.py        tables, figures, captioned demo videos
configs/                     smoke (CI), quick and main (cluster), ablation/ (which planner settings work)
hpc/                         environment setup, SLURM jobs, and run_here.sh for GPU machines without SLURM
```

## License

MIT
