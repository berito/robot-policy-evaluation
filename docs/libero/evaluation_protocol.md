# LIBERO evaluation protocol: OpenVLA and π0.5

How the two models are evaluated on LIBERO, and where our setup matches or differs from the published one.
Read from the authors' code: OpenVLA `experiments/robot/libero/run_libero_eval.py` (commit c8f03f4) and
OpenPI `examples/libero/main.py` (commit 215abfb).

## Principle
Each model runs through **its own authors' evaluation script, unchanged**, with that script's settings. Our
wrappers (`scripts/libero/openvla_eval.py`, `scripts/libero/pi05_eval.py`) only add measurements around it:
time per model call, peak GPU memory, one video and one JSON line per episode. Nothing in the episode loop
(preprocessing, action post-processing, step limits) is ours.

## Settings both repos share
| Setting | Value |
|---|---|
| Suite | `libero_spatial` (10 tasks) |
| Episodes | 10 tasks x 50 trials = 500; trial *i* starts from LIBERO's fixed initial state *i* |
| Steps waited at the start | 10, with the no-op action (objects settle) |
| Max steps | 220 for `libero_spatial` (280 / 300 / 520 for object / goal / 10) |
| Render size | 256 x 256 |
| Image flip | rotate 180 degrees (`[::-1, ::-1]`), as in the training data |
| Default seed | 7 |
| Success | LIBERO's own `done` flag |

## Settings that differ (each model keeps its own, because its checkpoint was trained that way)
| Setting | OpenVLA | π0.5 (OpenPI) |
|---|---|---|
| Cameras | third-person only | third-person + wrist |
| Robot state | not used | 8 numbers (position, axis-angle, gripper) |
| Image to 224 x 224 | lanczos3 resize, then **center crop** (90% area) and resize back | resize **with padding** (keeps aspect ratio) |
| Actions per model call | 1 (7 tokens decoded one at a time) | chunk of 10, the first **5** executed, then re-plan |
| Gripper post-processing | binarize to -1 or +1 and flip sign (dataset convention) | none |
| `env.seed(...)` | hard-coded 0 | the run seed (7) |
| Denoising steps | n/a | 10 (flow matching, default `num_steps`) |

`env.seed` changes object positions slightly even with fixed initial states (a comment in OpenPI's code says so).
We keep each repo's default, because that is how the published numbers were made.

## How the published numbers were measured
- **OpenVLA:** 500 episodes per suite, averaged over 3 seeds (paper, Appendix E). LIBERO-Spatial: 84.7 +/- 0.9%.
- **π0.5:** not stated in the OpenPI README. The script's defaults (50 trials per task, seed 7) suggest one run
  of 500 episodes per suite; we treat this as an assumption.

## OpenVLA: our run vs. the paper

### Same as the paper
| Setting | Paper / authors | Ours |
|---|---|---|
| Checkpoint | `openvla/openvla-7b-finetuned-libero-spatial` | same |
| Script and flags | `run_libero_eval.py --task_suite_name libero_spatial --center_crop True` | same script, same flags |
| Episodes per seed | 500 (10 tasks x 50), fixed initial states | same |
| Wait / max steps | 10 / 220 | same |
| Image | 256 render resized to 224, center crop 90% | same |
| Decoding | greedy (`do_sample=False`) | same |
| Precision | bf16 | bf16 (fits on a 16 GB GPU, see [openvla_precision.md](openvla_precision.md)) |
| Main versions | Python 3.10.13, PyTorch 2.2.0, transformers 4.40.1, flash-attn 2.5.5 | Python 3.10.12, same three |

### Different from the paper
| Difference | Why | Expected effect |
|---|---|---|
| 1 seed (7), not 3 averaged | an estimated 9 h per seed on an RTX A4000 | none on the expected rate; the protocol reports a 95% interval over 500 episodes instead of a spread over seeds. With greedy decoding, fixed initial states and a fixed `env.seed(0)`, the seed should change little |
| GPU: RTX A4000 16 GB, not A100 | hardware | the authors note results "may vary slightly" on other GPUs (non-deterministic GPU math) |
| Packages the authors did not pin, set to older versions: protobuf 3.20.3, tensorflow-metadata 1.16.1, wandb 0.17.9, accelerate 0.30.1, mujoco 3.2.3, bddl 1.0.1 | the newest versions fail with the pinned ones | none expected for the first four (import and loading only); **mujoco** is the physics engine, so its version could change the simulation slightly |
| LIBERO code from OpenPI's submodule | one simulator copy for both models | same upstream repo; the exact commit may differ from the authors' |
| TensorFlow center crop on the CPU | TensorFlow would otherwise reserve the whole GPU | same operation; float rounding only |
| One task per process (model reloaded per task) | the run can resume after a crash | the random-number state restarts per task; no effect expected with greedy decoding |

## Reporting
Every success rate is given with a 95% Wilson interval. With 500 episodes and a rate near 80%, the interval is
about +/- 3.5 points. Two models evaluated on the same 500 initial states are compared episode by episode with an
exact McNemar test. A difference is called a difference only when the test supports it.
