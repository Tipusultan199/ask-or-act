# Ask-or-Act: a robot planner that knows when to ask

![The robot places the red cube on its own, asks which cylinder, then finishes](media/demo_ambiguous.gif)

*A test episode from the main run, replayed and sped up. The instruction says "the cylinder", but there are two. The robot places the red cube without asking, then asks which cylinder. Its own top guess was the green one (62%); the person wanted the orange one.*

A language-model agent for long-horizon tabletop manipulation with a simulated **Kinova Gen3** arm. It acts when it is sure, asks the person when it is not, and recovers when a step fails. **Conformal prediction** decides when to ask, so the rate of wrong actions is bounded by a level you choose, instead of by a hand-tuned confidence threshold.

## Results

Physics simulation (robosuite / MuJoCo, Kinova Gen3), Qwen3-8B served by vLLM on one H100, 200 calibration tasks and 200 unseen test tasks over the four task families below, 12 policies: 2,400 test episodes, none of which crashed.

| Policy | Task success (95% CI) | Episodes with a question | Coverage (target) |
|---|---:|---:|---:|
| never ask | 65.0% (58.2–71.3) | 0% | – |
| open loop (plan once, no feedback) | 55.0% (48.1–61.7) | 0% | – |
| confidence threshold 0.9 | 88.0% (82.8–91.8) | 69.0% | – |
| **conformal, ε = 0.1** | **92.0% (87.4–95.0)** | 70.0% | 92.0% (90%) |
| conformal, ε = 0.15 | 85.5% (80.0–89.7) | 66.5% | 83.5% (85%) |
| the model decides (`self`) | 92.5% (88.0–95.4) | 34.5% | – |
| always ask | 99.0% (96.4–99.7) | 100% | – |

![Task success against how often the robot asks](media/success_vs_help.png)

* **Asking and feedback both matter.** Success rises from 65% when the robot never asks to 99% when it always asks. Planning once without feedback fails every perturbed task (0%); the closed-loop policies solve 80–98% of them.
* **Conformal prediction keeps its stated error rate.** The share of test tasks whose every prediction set held a correct action met the 1−ε target at ε = 0.05 and 0.1 and was 1.5 points under at 0.15. At ε = 0.2 and 0.25 it was 4.5 and 5 points under, inside the spread expected with 200 calibration and 200 test tasks (the test set drew more of the harder task types).
* **At the same question rate, conformal beats a confidence threshold:** 92% against 88% success (70% and 69% of episodes with a question), mostly on ambiguous instructions (87% against 77%).
* **Letting the reasoning model decide for itself is the most question-efficient.** It reaches the same overall success while asking in half as many episodes, but it comes with no error-rate guarantee and does worse on ambiguous instructions (82%). About two-thirds of conformal's unneeded questions offer only correct options ("which one first?" when any order works).
* **Physics.** About 1 in 10 pick-and-place skills fails: slips, missed grasps and the scheduled drops. Closed-loop recovery handles nearly all of them. Even the always-ask policy failed 2 of 200 tasks, both times because the same grasp kept missing.

<p><img src="media/coverage.png" width="44%" alt="Coverage on unseen test tasks against the target"> <img src="media/success_by_family.png" width="54%" alt="Success by task family"></p>

The planner settings (reasoning on; option scores averaged over 4 presentations with the options rotated and the scene shuffled) were chosen by a six-way ablation in the symbolic world, `configs/ablation/`.

### Demo videos

Test episodes from the run above, replayed with the run's saved model replies and the same physics seed, so they show exactly what was scored (`ask-or-act demo --split test --task ... --replay results/main`).

| Unclear instruction | A grasp slips | Impossible task |
|---|---|---|
| Acts on the clear step, asks only which cylinder ([video](media/test-ambiguous-0000_conformal-0.1.mp4)) | The red cylinder falls; the robot picks it up again ([video](media/test-perturbed-0000_conformal-0.1.mp4)) | There is no blue cylinder, so the robot says so ([video](media/test-infeasible-0000_conformal-0.1.mp4)) |

![A grasp slips and the robot recovers](media/demo_perturbed.gif)

### Limitations

* The planner's prompt holds what was done but not the questions and answers, as in KnowNo, so the calibration path matches the test path. The cost: in two-step ambiguous tasks the robot sometimes loses an earlier answer and asks again or guesses wrong.
* In multi-object tasks a prediction set often holds several correct actions, and the robot asks about the order although any order works.
* The skill is a scripted grasp that uses the simulator's object poses (no vision), and the person is simulated.
* One model, one simulator and one run; the coverage guarantee holds on average over tasks, not for each task.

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
