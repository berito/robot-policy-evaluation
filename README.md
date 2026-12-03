<div align="center">

# Robot Policy Evaluation

**Tokens, diffusion or flow matching: what each way of producing robot actions costs and buys.**

[![tests](https://github.com/berito/robot-policy-evaluation/actions/workflows/tests.yml/badge.svg)](https://github.com/berito/robot-policy-evaluation/actions/workflows/tests.yml)
![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![PyTorch 2.11](https://img.shields.io/badge/PyTorch-2.11-EE4C2C?logo=pytorch&logoColor=white)
![LeRobot 0.7.0](https://img.shields.io/badge/LeRobot-0.7.0-FFD21E?logo=huggingface&logoColor=black)
![Tested on RTX A4000 16 GB](https://img.shields.io/badge/Tested%20on-RTX%20A4000%2016%20GB-76B900?logo=nvidia&logoColor=white)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue)](LICENSE)

<img src="docs/images/action_representations_trajectories.png" alt="Same data, four ways to output actions" width="100%">

<sub>Two valid paths around an obstacle: regression averages them and collides every time; tokens, diffusion
and flow matching keep both.</sub>

</div>

## About

Robot policies differ most in how they produce actions. OpenVLA writes each action as a sequence of tokens, like
words. Diffusion Policy starts from noise and removes it step by step. π0.5 uses flow matching, which moves noise
to an action along a learned path in a few steps. This repository reproduces published policies with their
authors' own code and compares them under one protocol. Every result here was produced on a single 16 GB GPU.

<table>
<tr>
<td width="33%" valign="top">
<p align="center"><img src="https://img.shields.io/badge/LIBERO-Reproduce-1F4E79?style=for-the-badge" alt="LIBERO"></p>
<p>OpenVLA and π0.5 run with their authors' code on a simulated robot arm doing tabletop tasks from language
instructions, and compared with the published numbers.</p>
</td>
<td width="33%" valign="top">
<p align="center"><img src="https://img.shields.io/badge/PushT-Train-C0392B?style=for-the-badge" alt="PushT"></p>
<p>Diffusion Policy and the same policy with a flow-matching head, trained here to compare action
representations with everything else fixed.</p>
</td>
<td width="33%" valign="top">
<p align="center"><img src="https://img.shields.io/badge/Analyses-CPU-8E44AD?style=for-the-badge" alt="Analyses"></p>
<p>Short experiments that show the ideas in isolation: action representations, action tokenization, robot data
formats and model internals.</p>
</td>
</tr>
</table>

Each result comes with a 95% interval, and two settings run on the same episodes are compared with a paired test.
An ablation is a new settings file, and a new model needs only a wrapper around its authors' evaluation script.

## Results

### PushT: diffusion vs. flow matching

LeRobot `gym-pusht`, 3 seeds x 50 episodes, trained here.

| Policy | Sampling steps | Success | 95% interval | Time per action chunk |
|---|:---:|:---:|:---:|:---:|
| Diffusion Policy | 100 | 61.3% (92/150) | 53% to 69% | 1,098 ms |
| Same policy, flow-matching head | 10 | 60.7% (91/150) | 53% to 68% | 103 ms |
| Same policy, flow-matching head | 5 | 62.0% (93/150) | 54% to 69% | 54 ms |

<p align="center"><img src="docs/images/pusht_flow_vs_diffusion.png" alt="PushT: diffusion head vs. flow-matching head" width="90%"></p>

With the same network, data and training, flow matching reaches the same success with 10 sampling steps instead
of 100, about ten times faster. The paired test finds no difference in success (p = 1.0).
Details: [Diffusion Policy](docs/pusht/diffusion_policy.md), [flow-matching head](docs/pusht/flow_matching_head.md).

### LIBERO-Spatial: reproducing published models

10 tasks x 50 fixed starting scenes.

<table>
<tr>
<td width="25%" valign="top"><img src="docs/images/libero_agentview_rotated.png" alt="LIBERO agent view" width="100%"></td>
<td valign="top">

| Model | Published | Ours | Time per model call | GPU memory |
|---|:---:|:---:|:---:|:---:|
| OpenVLA 7B | 84.7 +/- 0.9% | 80% (16/20), 95% interval 58% to 92% | 383 ms (1 action) | 15.8 GB |
| π0.5 | 98.8% | not run yet | | |

</td>
</tr>
</table>

The OpenVLA number is a 20-episode check; the full 500-episode runs are still to come. How our setup matches the
published one: [evaluation protocol](docs/libero/evaluation_protocol.md). OpenVLA in bf16 fits on the 16 GB RTX A4000;
8-bit and 4-bit loading save memory but are not faster ([precision check](docs/libero/openvla_precision.md)).

### Analyses

The figure at the top is the first of four analyses; all four are in [docs/analyses.md](docs/analyses.md):

| Analysis | Question |
|---|---|
| Action representations | What do regression, tokens, diffusion and flow matching do with two valid answers? |
| Action tokenization | How many tokens and how much precision do binning and FAST cost on LIBERO actions? |
| Robot data formats | How do LeRobot and RLDS store the same LIBERO demonstrations? |
| Model internals | Which parts of a policy run, with which tensor shapes, to predict one action chunk? |

## Installation

Requirements: Linux, an NVIDIA GPU, [uv](https://docs.astral.sh/uv/), git, ffmpeg, and about 60 GB of disk for all
environments and checkpoints. Everything installs inside the repository folder.

### Tested on

| | |
|---|---|
| OS | Ubuntu 22.04 |
| GPU | NVIDIA RTX A4000, 16 GB |
| NVIDIA driver | 580 |
| Main environment | Python 3.12, PyTorch 2.11 with CUDA 12.8, LeRobot 0.7.0 |
| Peak GPU memory | PushT training 11.4 GB, OpenVLA 7B in bf16 15.8 GB |

All results in this README come from this machine.

### Install

```bash
git clone --recursive https://github.com/berito/robot-policy-evaluation.git
cd robot-policy-evaluation
source env.sh                                  # in every new shell
bash scripts/setup/install_lerobot_env.sh      # main environment (LeRobot 0.7.0)
```

The LIBERO models each need their own environment and checkpoint; see [docs/installation.md](docs/installation.md).

## Reproducing the results

Long commands can be stopped and started again: finished checkpoints, seeds and tasks are skipped. Run them in
`tmux`. To check a pipeline in a few minutes first, put `PROFILE=quick` in front of the command.

<details>
<summary><b>PushT, Diffusion Policy</b> (about 2 hours of training on an RTX A4000)</summary>

```bash
CFG=configs/pusht/diffusion.env
bash scripts/lerobot/train.sh $CFG
bash scripts/lerobot/evaluate.sh $CFG
bash scripts/lerobot/benchmark_latency.sh $CFG
bash scripts/pusht/diffusion/sweep_inference.sh
bash scripts/pusht/diffusion/make_report.sh     # writes results/diffusion_pusht/report.md
```

</details>

<details>
<summary><b>PushT, flow-matching head</b> (after the Diffusion Policy above)</summary>

```bash
bash scripts/lerobot/train.sh configs/pusht/flow_matching.env
bash scripts/pusht/flow_matching/evaluate.sh
bash scripts/pusht/flow_matching/benchmark_latency.sh
bash scripts/pusht/flow_matching/compare_heads.sh
```

</details>

<details>
<summary><b>LIBERO</b> (about 9 hours per model)</summary>

```bash
bash scripts/libero/run_suite.sh openvla openvla_seed7 50 "0 1 2 3 4 5 6 7 8 9" --seed 7
bash scripts/libero/run_suite.sh pi05 pi05_seed7 50 "0 1 2 3 4 5 6 7 8 9" --seed 7
python -m robot_policy_eval.libero.compare pi05_seed7 openvla_seed7
```

</details>

<details>
<summary><b>Analyses</b> (CPU only)</summary>

```bash
bash scripts/analysis/run_all.sh
```

</details>

## Reproducing another paper

To add a model on LIBERO:

1. Add the authors' repository as a git submodule in `third_party/` and write an install script for its
   environment in `scripts/setup/`.
2. Describe the model in `configs/libero/models/<model>.env` and download its checkpoint with
   `bash scripts/setup/download_checkpoints.sh <model>`.
3. Write `scripts/libero/<model>_eval.py`, a small wrapper that runs the authors' evaluation script unchanged and
   records every episode: success, time per model call and a video.
4. Run the benchmark: `bash scripts/libero/run_suite.sh <model> <run name> 50 "0 1 2 3 4 5 6 7 8 9"`. It writes a
   summary with 95% intervals.
5. Compare with the paper and with the other models:
   `python -m robot_policy_eval.libero.compare <run name> <other runs>`.
6. Write down what matched, what differed and why, starting from
   [docs/templates/model_reproduction.md](docs/templates/model_reproduction.md).

Only steps 1 to 3 need new code. [CONTRIBUTING.md](CONTRIBUTING.md#add-a-model-on-libero) has the details, with
the two existing wrappers as examples.

## Your own experiments

An experiment is a settings file in `configs/`. For an ablation, write one that loads the baseline and changes one
line, run the same `scripts/lerobot/` commands on it, and compare the two on the same episodes:

```bash
python -m robot_policy_eval.compare_evals diffusion_pusht diffusion_pusht_horizon32
```

[CONTRIBUTING.md](CONTRIBUTING.md) covers ablations and adding a new policy. All settings are listed in
[docs/configuration.md](docs/configuration.md).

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

| Work | Link |
|---|---|
| Diffusion Policy | [arXiv:2303.04137](https://arxiv.org/abs/2303.04137) |
| Flow matching | [arXiv:2210.02747](https://arxiv.org/abs/2210.02747) |
| OpenVLA | [arXiv:2406.09246](https://arxiv.org/abs/2406.09246) |
| π0 | [arXiv:2410.24164](https://arxiv.org/abs/2410.24164) |
| π0.5 | [arXiv:2504.16054](https://arxiv.org/abs/2504.16054) |
| FAST | [arXiv:2501.09747](https://arxiv.org/abs/2501.09747) |
| LIBERO | [arXiv:2306.03310](https://arxiv.org/abs/2306.03310) |
| LeRobot | [huggingface/lerobot](https://github.com/huggingface/lerobot) |

## License

MIT, see [LICENSE](LICENSE). The code in `third_party/` and the model checkpoints keep their own licenses.

Built on [LeRobot](https://github.com/huggingface/lerobot),
[OpenPI](https://github.com/Physical-Intelligence/openpi), [OpenVLA](https://github.com/openvla/openvla) and
[LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO).
