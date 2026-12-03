# Diffusion Policy on PushT

Train LeRobot's Diffusion Policy from scratch on PushT, evaluate it, and measure how two inference settings
(denoising steps, actions executed per chunk) trade success against speed.

Settings: `configs/pusht/diffusion.env`. Training, evaluation and latency use the generic `scripts/lerobot/`
commands; the sweep, videos and report are in `scripts/pusht/diffusion/`. The commands are in the
[README](../../README.md#reproducing-the-results); they write the full report, all numbers and the rollout videos (`make_videos.sh`) to
`results/diffusion_pusht/`.

## Setup
- Task: `gym-pusht`: push a T-shaped block onto a target pose with a round end effector. Observation: a 96x96
  RGB top-down image and the 2-D agent position; action: a 2-D target position. An episode succeeds when the block
  covers the target region above the environment's threshold; limit 300 steps at 10 Hz.
- Data: `lerobot/pusht`: 206 human demonstrations, 25,650 frames at 10 Hz.
- Policy: LeRobot's Diffusion Policy with the architecture of the released `lerobot/diffusion_pusht`:
  ResNet18 with GroupNorm trained from scratch, 84x84 random crop, 2 observation steps, chunks of 16 actions of
  which 8 are executed, 1-D conditional U-Net, DDPM with 100 training timesteps, epsilon prediction. 263 M parameters
  (U-Net 252 M, image encoder 11 M).
- Training: 50,000 steps, batch 64, Adam (lr 1e-4, cosine schedule, 500 warm-up steps), training seed 1000.
  2.2 h on an RTX A4000, 11.1 GiB peak GPU memory. The step count fits a 3-hour budget at the throughput measured by
  `scripts/lerobot/measure_train_speed.sh` and is fixed in the settings file.
- Evaluation: 3 evaluation seeds x 50 episodes; seed *s* fixes the initial states, so every setting can be
  evaluated on the same episodes.

## Result
| | Success | 95% interval | Latency per chunk (GPU, batch 1) |
|---|---|---|---|
| All 150 episodes | 61.3% (92/150) | 53.3% to 68.8% | 1,098 ms |
| Per seed | 64%, 60%, 60% | | |

The training loss fell from 0.588 to 0.011 (noise-prediction MSE). The loss says little about task success, which
is why the policy is judged by rollouts.

![Training loss](../images/pusht_diffusion_loss_curve.png)

## Inference sweep
Evaluation only, no retraining: change one setting, keep the other at its trained value.

Fixed before the sweep was run: Success uses 95% Wilson intervals. A "clear drop" is a lower rate whose interval
does not overlap the default's; overlapping intervals count as "no detectable change".

| Hypothesis | Prediction | Rule |
|---|---|---|
| H1: latency vs. denoising steps | latency is dominated by the U-Net passes, so it grows linearly with the step count | latency per step varies by less than 25% across settings |
| H2: success vs. denoising steps | the sampler was trained with 100 steps; striding hurts: no detectable drop at 50, a clear drop at 10 | both parts must hold |
| H3: success vs. executed actions | re-planning more often reacts sooner to contact: 1 and 4 not worse than 8; 15 (1.5 s open loop) worse than 8 | no clear drop at 1 or 4, and a lower point estimate at 15 |
| H4: latency vs. executed actions | the same chunk is predicted and only sliced, so model time per episode scales with 1 / executed actions | follows from the code; computed, not tested |

Denoising steps: 3 seeds x 50 episodes. Executed actions: seed 1000, 50 episodes.

| Setting | Success | 95% interval | Latency per chunk |
|---|---|---|---|
| 10 denoising steps | 58.0% (87/150) | 50.0% to 65.6% | 113 ms |
| 25 denoising steps | 56.7% (85/150) | 48.7% to 64.3% | 278 ms |
| 50 denoising steps | 56.7% (85/150) | 48.7% to 64.3% | 565 ms |
| **100 denoising steps (trained)** | 61.3% (92/150) | 53.3% to 68.8% | 1,098 ms |
| 1 executed action per chunk | 40.0% (20/50) | 27.6% to 53.8% | 1,098 ms per action |
| 4 executed actions | 44.0% (22/50) | 31.2% to 57.7% | 274 ms per action |
| **8 executed actions (trained)** | 64.0% (32/50) | 50.1% to 75.9% | 137 ms per action |
| 15 executed actions | 52.0% (26/50) | 38.5% to 65.2% | 73 ms per action |

![Results](../images/pusht_diffusion_results.png)

**Outcome.**
- **H1 held.** Latency per denoising step stayed between 10.98 and 11.30 ms (3% spread).
- **H2 did not hold.** Even 10 steps showed no detectable drop. Planning becomes about 10x faster at no measurable
  cost in success, at this sample size.
- **H3 held by its rule** (no clear drop at 1 or 4; 15 below 8), but the direction was not as predicted: 1 and 4
  executed actions had the lowest point estimates (40%, 44%). Why re-planning more often did not help was not
  tested here.
- H4 (computed): model time per 300-step episode is about 329 s at 1 executed action, 82 s at 4, 41 s at 8,
  22 s at 15.

Paired tests, added after the sweep and not part of the rules above. Overlapping intervals are a weak test,
because every setting ran on the same episodes. An exact McNemar test on those shared episodes
(`python -m robot_policy_eval.compare_evals`) gives:

| Setting vs. trained setting | Difference | Episodes only the setting solves / only the trained one solves | p |
|---|---|---|---|
| 10 denoising steps vs. 100 | -3.3 points | 31 / 36 | 0.63 |
| 25 denoising steps vs. 100 | -4.7 points | 29 / 36 | 0.46 |
| 50 denoising steps vs. 100 | -4.7 points | 31 / 38 | 0.47 |
| 1 executed action vs. 8 | -24 points | 6 / 18 | **0.023** |
| 4 executed actions vs. 8 | -20 points | 6 / 16 | 0.053 |
| 15 executed actions vs. 8 | -12 points | 10 / 16 | 0.33 |

So the denoising-step result stands (no difference shown), but re-planning after every action is worse than
executing 8 actions, a difference the interval rule missed. 4 executed actions is borderline. These are tests
after the fact, on one seed of 50 episodes, so they suggest a follow-up rather than settle the question.

## What this shows and does not show
- The pipeline (LeRobot 0.7.0, an RTX A4000, 2.2 h of training) gives a Diffusion Policy that solves PushT in
  about 61% of episodes. The spread across seeds (60% to 64%) comes from initial states only.
- One training seed was run, so the intervals cover episode sampling, not training randomness.
- It is not a reproduction of published PushT numbers: training is shorter than the reference recipes, and the
  released `lerobot/diffusion_pusht` checkpoint was not evaluated for comparison.
- With 50 episodes per setting (the executed-actions sweep), differences smaller than about 15 to 20 points are
  inside the intervals; with 150 (the denoising-step sweep), the intervals are about +/- 8 points.
  "No detectable change" means no difference at that resolution, not equality.
- Latency is model-only on the RTX A4000 at batch size 1. It excludes the simulator and pre-processing.

## From observation to action in the code
Paths are relative to the installed `lerobot` package (version 0.7.0).

- Observation: `gym-pusht` returns `pixels` (96x96 RGB) and `agent_pos`. `envs/utils.py:
  preprocess_observation` turns the image into float32 CHW in [0, 1] (`observation.image`) and the position into
  `observation.state`.
- Pre-processing: `policies/diffusion/processor_diffusion.py` uses the default pipeline (rename keys, add a batch
  dimension, move to the GPU, normalize). Images are normalized by mean and std; state and action are min/max
  scaled to [-1, 1], with statistics from the training set saved with the checkpoint.
- Observation history: `DiffusionPolicy.select_action` keeps the last 2 observations; at the start of an
  episode the queue is filled with copies of the first one.
- Encoding: `DiffusionRgbEncoder` crops to 84x84 (random in training, center at inference) and runs the ResNet18
  trunk, then a `SpatialSoftmax` that turns the feature map into 32 2-D keypoints, then a linear layer.
  `_prepare_global_conditioning` concatenates state and image features of both observation steps into one
  132-number vector.
- Prediction: The policy predicts 16 future actions jointly, as one 16x2 trajectory. Training
  (`compute_loss`) adds Gaussian noise at a random DDPM timestep and regresses the noise with a 1-D convolutional
  U-Net conditioned on that vector through FiLM. Inference (`conditional_sample`) starts from noise and applies the
  U-Net once per denoising step, so one chunk costs `num_inference_steps` U-Net passes plus one image encoding.
- Execution: `generate_actions` keeps 8 actions of the chunk, starting at the current time step.
  `select_action` returns them one per environment step, so a new chunk is predicted every 8 steps (receding
  horizon). The post-processor un-normalizes each action to pixel coordinates before `env.step`.
