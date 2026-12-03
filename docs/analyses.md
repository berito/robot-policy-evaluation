# Analyses

Small, CPU-only studies of how robot policies represent actions and data. Each one is one or two scripts in
`scripts/analysis/`, writes its numbers and plots to `results/<name>/`, and runs in minutes. To download the data and run them all:

```bash
source env.sh
bash scripts/analysis/run_all.sh                         # all four
bash scripts/analysis/run_all.sh action_tokenization     # or one
```

The robot data formats analysis also needs `bash scripts/setup/install_rlds_reader.sh`. The model internals
analysis traces the PushT Diffusion Policy only once it has been trained.

## Action representations: one task with two valid answers
`scripts/analysis/action_representations_two_paths.py` writes `results/action_representations/`

A point must go from (0, -1) to (0, +1) around a round obstacle at the origin. Half the demonstrations go left,
half go right, and nothing in the start position says which. A policy that averages the two answers drives
straight into the obstacle. Four output heads are trained on the same data with the same MLP size and number of
steps, and each draws 500 trajectories:

| Head | Like | Into the obstacle | Left / right | Note |
|---|---|---|---|---|
| Regression (MSE) | ACT, plain regression | 100% | 0% / 0% | predicts the average of the two paths |
| Tokens (64 bins, autoregressive) | OpenVLA, RT-2 | 0.2% | 50% / 50% | 32 tokens per chunk (16 waypoints x 2), one at a time |
| Diffusion (DDPM, 100 steps) | Diffusion Policy | 1.2% | 47% / 52% | |
| Flow matching (10 Euler steps) | π0, π0.5 | 2.8% | 47% / 51% | |

![Sampled trajectories of the four heads](images/action_representations_trajectories.png)

Regression fails because it fits the mean; the other three keep both modes. The number of sampling steps matters
for the two iterative heads:

![Effect of sampling steps](images/action_representations_sampling_steps.png)

With 1 step, flow matching collapses to the mean (89% of
samples in the middle) and diffusion returns little more than noise (it misses the goal by 1.7 units). With 2 steps,
both hit the obstacle in about 30% of samples; at 5 steps 7% (flow) and 12% (diffusion); at 20 steps 1 to 3%.

## Action tokenization: binning vs. FAST
`scripts/analysis/action_tokenization.py` writes `results/action_tokenization/`

How many tokens a chunk of LIBERO actions costs, and how much precision is lost, with OpenVLA-style binning
(256 bins per value) and with FAST (DCT over time, then BPE; `physical-intelligence/fast`). Data: all 1,693
LIBERO demonstrations from `lerobot/libero`, split 80/20 by episode; errors are on the test split, in
normalised units ([-1, 1] = 1st to 99th percentile).

| Chunk length | Binning: tokens | Binning: mean error | FAST: tokens (mean / max) | FAST: mean error |
|---|---|---|---|---|
| 10 steps | 70 | 0.0023 | 15.6 / 34 | 0.017 |
| 25 steps | 175 | 0.0023 | 35.8 / 77 | 0.015 |
| 50 steps | 350 | 0.0023 | 76.0 / 131 | 0.017 |

Binning's token count grows with the chunk length (7 per step); FAST's grows with how much the motion changes,
about 4 to 5 times fewer tokens here, at a larger rounding error. With a BPE vocabulary fitted on LIBERO, the FAST scale trades the two (scale 5: 9.6
tokens, error 0.027; scale 20: 20.4 tokens, error 0.009, at 10 steps). A BPE vocabulary fitted on LIBERO
itself saves tokens only on long chunks (63.5 vs. 76.0 at 50 steps).

![Tokens and error per chunk](images/action_tokenization_tokens_and_error.png)

## Robot data formats: LeRobot vs. RLDS
`scripts/analysis/read_rlds_episodes.py`, `scripts/analysis/compare_lerobot_and_rlds.py` write
`results/robot_data_formats/`

The same LIBERO demonstrations stored in two formats: LeRobot (parquet tables + AV1 videos) and RLDS (TFRecord,
the format OpenVLA trains on). The RLDS file is read without TensorFlow, using the small `tfrecord` package.

| What one time step holds | LeRobot | RLDS |
|---|---|---|
| Action | `action`: 7 floats (a column in a parquet table) | `steps/action`: 7 floats |
| Robot state | `observation.state`: 8 floats | `steps/observation/state`: 8 floats, plus `joint_state`: 7 floats |
| Camera images | not in the table: 2 AV1 videos per episode chunk, the frame is found by timestamp | 2 JPEG images stored inside the step (33 kB per step) |
| Language | `task_index` (an integer); the text is stored once in `meta/tasks.parquet` | the full instruction text, repeated in every step |
| Episode bookkeeping | `episode_index`, `frame_index`, `index`, `timestamp` | `is_first`, `is_last`, `is_terminal` |
| Reward / discount | not stored | `reward` (1 on the final step of a demo), `discount` |
| Normalisation statistics | precomputed in `meta/stats.json` | not stored; computed by the training code |

Size: 74 bytes per step for the LeRobot table (images are separate video files), 36 kB per step for RLDS, almost
all of it JPEG images. All 27 RLDS episodes checked appear in the LeRobot dataset with identical actions and length.

## Model internals: one observation to one action chunk
`scripts/analysis/trace_forward_pass.py` writes `results/model_internals/`

Every named part of a policy is wrapped so that one call of `predict_action_chunk` logs which parts run, how
often, and the tensor shapes going in and out; parameters are counted per part. Done for the Diffusion Policy
trained in [diffusion_policy.md](pusht/diffusion_policy.md) (263 M parameters), SmolVLA (`lerobot/smolvla_base`, 450 M) and π0.5 (4.1 B, built from its config with
random weights: the shapes are the same as the released model and no gated download is needed).
