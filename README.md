# robot-policy-evaluation

Robot policies differ most in how they produce actions. OpenVLA writes each action as a sequence of tokens, like
words. Diffusion Policy starts from noise and removes it step by step. π0.5 uses flow matching, which moves noise
to an action along a learned path in a few steps. This repository reproduces published policies with their authors'
own code and compares them, to measure what those choices cost and buy. Everything runs on one 16 GB GPU:

- it runs OpenVLA and π0.5 on LIBERO, a simulated robot arm doing tabletop tasks from language instructions, and
  checks our numbers against the papers;
- it trains smaller policies itself on PushT, a 2D task of pushing a T-shaped block into place: Diffusion Policy,
  and the same policy with a flow-matching head, to compare action representations with everything else fixed;
- it includes a few short analyses that show the ideas in isolation, such as why plain regression fails when a task
  has two correct answers.

Each result comes with a 95% interval, and two settings run on the same episodes are compared with a paired test.
The code is also meant as a starting point for your own experiments: an ablation is a new settings file, and a
new model needs only a wrapper around its authors' evaluation script.

## Results

**PushT** (LeRobot `gym-pusht`, 3 seeds × 50 episodes, trained here):

| Policy | Sampling steps | Success | 95% interval | Time per action chunk |
|---|---|---|---|---|
| Diffusion Policy | 100 | 61.3% (92/150) | 53% to 69% | 1,098 ms |
| Same policy, flow-matching head | 10 | 60.7% (91/150) | 53% to 68% | 103 ms |
| Same policy, flow-matching head | 5 | 62.0% (93/150) | 54% to 69% | 54 ms |

With the same network, data and training, flow matching reaches the same success with 10 sampling steps instead of
100, about ten times faster. The paired test finds no difference in success (p = 1.0). Details:
[Diffusion Policy](docs/pusht/diffusion_policy.md), [flow-matching head](docs/pusht/flow_matching_head.md).

**LIBERO-Spatial** (10 tasks × 50 fixed starting scenes):

| Model | Published | Ours | Time per model call | GPU memory |
|---|---|---|---|---|
| OpenVLA 7B | 84.7 ± 0.9% | 80% (16/20) in a 20-episode check, 95% interval 58% to 92% | 383 ms (1 action) | 15.8 GB |
| π0.5 | 98.8% | not run yet | | |

The full 500-episode runs are still to come. How our setup matches the published one:
[evaluation protocol](docs/libero/evaluation_protocol.md). OpenVLA fits on a 16 GB GPU in bf16; 8-bit and 4-bit
loading save memory but are not faster ([precision check](docs/libero/openvla_precision.md)).

**Analyses:** on a task with two valid paths around an obstacle, regression averages them and drives into the
obstacle every time, while tokens, diffusion and flow matching keep both paths. This and three more are in
[docs/analyses.md](docs/analyses.md).

## Installation

You need Linux, an NVIDIA GPU with 16 GB, [uv](https://docs.astral.sh/uv/), git and ffmpeg, and about 60 GB of disk
for all environments and checkpoints. Everything installs inside the repository folder.

```bash
git clone --recursive <repository URL> robot-policy-evaluation
cd robot-policy-evaluation
source env.sh                                  # in every new shell
bash scripts/setup/install_lerobot_env.sh      # main environment (LeRobot 0.7.0)
```

The LIBERO models each need their own environment and checkpoint; see [docs/installation.md](docs/installation.md).

## Reproducing the results

Long commands can be stopped and started again: finished checkpoints, seeds and tasks are skipped. Run them in
`tmux`. To check a pipeline in a few minutes first, put `PROFILE=quick` in front of the command.

PushT, Diffusion Policy (about 2 hours of training on an RTX A4000):

```bash
CFG=configs/pusht/diffusion.env
bash scripts/lerobot/train.sh $CFG
bash scripts/lerobot/evaluate.sh $CFG
bash scripts/lerobot/benchmark_latency.sh $CFG
bash scripts/pusht/diffusion/sweep_inference.sh
bash scripts/pusht/diffusion/make_report.sh     # writes results/diffusion_pusht/report.md
```

PushT, flow-matching head (after the Diffusion Policy above):

```bash
bash scripts/lerobot/train.sh configs/pusht/flow_matching.env
bash scripts/pusht/flow_matching/evaluate.sh
bash scripts/pusht/flow_matching/benchmark_latency.sh
bash scripts/pusht/flow_matching/compare_heads.sh
```

LIBERO (about 9 hours per model):

```bash
bash scripts/libero/run_suite.sh openvla openvla_seed7 50 "0 1 2 3 4 5 6 7 8 9" --seed 7
bash scripts/libero/run_suite.sh pi05 pi05_seed7 50 "0 1 2 3 4 5 6 7 8 9" --seed 7
python -m robot_policy_eval.libero.compare pi05_seed7 openvla_seed7
```

Analyses (CPU only): `bash scripts/analysis/run_all.sh`

## Reproducing another paper

Every reproduction here follows the same steps. To add a model on LIBERO:

1. Add the authors' repository as a git submodule in `third_party/` and write an install script for its
   environment in `scripts/setup/`.
2. Describe the model in a settings file, `configs/libero/models/<model>.env`, and download its checkpoint with
   `bash scripts/setup/download_checkpoints.sh <model>`.
3. Write `scripts/libero/<model>_eval.py`, a small wrapper that runs the authors' evaluation script unchanged and
   records every episode: success, time per model call and a video.
4. Run the benchmark: `bash scripts/libero/run_suite.sh <model> <run name> 50 "0 1 2 3 4 5 6 7 8 9"`. It writes a
   summary with 95% intervals.
5. Compare with the paper and with the other models:
   `python -m robot_policy_eval.libero.compare <run name> <other runs>`.
6. Write down what matched, what differed and why, starting from
   [docs/templates/model_reproduction.md](docs/templates/model_reproduction.md).

Only steps 1 to 3 need new code; the rest is shared. [CONTRIBUTING.md](CONTRIBUTING.md#add-a-model-on-libero) has
the details, with the two existing wrappers as examples.

## Your own experiments

An experiment is a settings file in `configs/`. For an ablation, write one that loads the baseline and changes one
line, run the same `scripts/lerobot/` commands on it, and compare the two on the same episodes:

```bash
python -m robot_policy_eval.compare_evals diffusion_pusht diffusion_pusht_horizon32
```

[CONTRIBUTING.md](CONTRIBUTING.md) walks through this, and through adding a new policy.
All settings are listed in [docs/configuration.md](docs/configuration.md).

## Repository layout

```
configs/      settings for each experiment and each LIBERO model
docs/         installation, configuration, and a write-up of every experiment
packages/     LeRobot policy plugins (the flow-matching head)
scripts/      lerobot/ (train, evaluate), libero/, pusht/, analysis/, setup/
src/          shared code: statistics, comparisons, run summaries
tests/        unit tests for the shared code
third_party/  OpenPI and OpenVLA, pinned as git submodules
```

Runs write to `outputs/` and `results/`, which are not tracked.

## Citation

If you use this code, please cite the work it builds on:
[Diffusion Policy](https://arxiv.org/abs/2303.04137),
[flow matching](https://arxiv.org/abs/2210.02747),
[OpenVLA](https://arxiv.org/abs/2406.09246),
[π0](https://arxiv.org/abs/2410.24164), [π0.5](https://arxiv.org/abs/2504.16054),
[FAST](https://arxiv.org/abs/2501.09747),
[LIBERO](https://arxiv.org/abs/2306.03310) and [LeRobot](https://github.com/huggingface/lerobot).

## License

MIT, see [LICENSE](LICENSE). The code in `third_party/` and the model checkpoints keep their own licenses.

This work builds on [LeRobot](https://github.com/huggingface/lerobot),
[OpenPI](https://github.com/Physical-Intelligence/openpi), [OpenVLA](https://github.com/openvla/openvla) and
[LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO).
