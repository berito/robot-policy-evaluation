# Configuration

Experiments are set up through plain settings files in `configs/` and a few environment variables. To change an
experiment, edit or copy its settings file.

## Environment variables
Set them in the shell before a command (`PROFILE=quick bash ...`). `env.sh` gives the defaults.

| Variable | Default | Effect |
|---|---|---|
| `PROFILE` | `full` | `quick` runs every stage of a PushT experiment with a few steps and episodes, to check the pipeline in minutes before the real run |
| `OUT_DIR` | `outputs/` | where runs write checkpoints, raw evaluation output and logs |
| `RESULTS_DIR` | `results/` | where summaries, tables, charts and short videos go |
| `TRAIN_SEED` | from the settings file | train the same experiment with another seed, in its own run folder `<RUN_NAME>_train_seed<seed>` |
| `CUDA_VISIBLE_DEVICES` | all GPUs | which GPU to use |
| `SERVER_PORT` | `8765` | port of a LIBERO policy server (π0.5) |
| `SERVER_ARGS` | the model's `SERVER_ARGS_DEFAULT` | arguments of the policy server, e.g. to serve another OpenPI checkpoint |

For a quick check that never mixes with real results:

```bash
PROFILE=quick OUT_DIR=/tmp/check/outputs RESULTS_DIR=/tmp/check/results \
  bash scripts/lerobot/train.sh configs/pusht/diffusion.env
```

## LeRobot experiments (`configs/pusht/*.env`)
Used by `scripts/lerobot/{measure_train_speed,train,evaluate,benchmark_latency}.sh <settings file>`. A settings
file is a bash file; it can `source` another one and override a few lines (see `configs/pusht/flow_matching.env`).

| Setting | Required | Meaning |
|---|---|---|
| `RUN_NAME` | yes | name of the run folders: `outputs/train/<RUN_NAME>/`, `outputs/eval/<RUN_NAME>/`, `results/<RUN_NAME>/` |
| `LABEL` | no | human-readable name used in tables (default: `RUN_NAME`) |
| `DATASET` | to train | LeRobot dataset on the Hugging Face Hub, e.g. `lerobot/pusht` |
| `ENV_TYPE` | yes | LeRobot simulation environment for evaluation, e.g. `pusht` |
| `POLICY_ARGS` | to train | bash array of `--policy.*` arguments of `lerobot-train`: policy type and architecture |
| `TRAIN_ARGS` | no | bash array of further `lerobot-train` arguments (optimizer, scheduler, data augmentation, ...) |
| `POLICY_PATH` | no | evaluate an existing policy (Hub id or folder) instead of training one; `train.sh` then does nothing |
| `BATCH_SIZE`, `NUM_WORKERS`, `LOG_FREQ` | to train | `lerobot-train` batch size, data-loader workers, log interval |
| `TRAIN_SEED` | to train | training seed |
| `TRAIN_STEPS`, `SAVE_FREQ` | no | optimizer steps and checkpoint interval; if `TRAIN_STEPS` is unset, `measure_train_speed.sh` sizes the run to `TRAIN_CAP_S` |
| `TRAIN_CAP_S` | to train | training time cap in seconds; the run stops there and its latest checkpoint is final |
| `STEP_BUDGET_FRACTION`, `SPEED_STEPS`, `SPEED_SKIP` | for sizing | share of the cap planned for steps; length of the throughput measurement and its warm-up |
| `EVAL_SEEDS` | yes | evaluation seeds; the same seed gives the same initial states in every setting |
| `EVAL_EPISODES`, `EVAL_BATCH` | yes | episodes per seed; episodes simulated in parallel |
| `EVAL_VARIANTS` | no | bash array of evaluation-only settings, each `"<name> <lerobot-eval arguments>"`, evaluated with the same seeds into `outputs/eval/<RUN_NAME>/<name>/` |
| `LATENCY_VARIANTS` | no | space-separated `key=value,key=value` policy overrides timed by `benchmark_latency.sh` |
| `LATENCY_REPS` | no | timed calls per setting (default 50) |
| `QUICK_STEPS`, `QUICK_SAVE_FREQ` | for `PROFILE=quick` | training steps and checkpoint interval of a quick check |

Experiment-specific settings (the sweep in `diffusion.env`, the step counts in `flow_matching.env`) are read only
by that experiment's scripts in `scripts/pusht/`.

## LIBERO models (`configs/libero/models/<model>.env`)
Used by `scripts/libero/run_suite.sh <model> ...` and `scripts/setup/download_checkpoints.sh <model>`.

| Setting | Required | Meaning |
|---|---|---|
| `EVAL_ENV` | yes | activation file of the environment the evaluation runs in (`configs/libero/environments/`) |
| `EVAL_SCRIPT` | yes | wrapper around the authors' evaluation script (`scripts/libero/<model>_eval.py`) |
| `CHECKPOINT` | yes | `hf:<repo id>` or `gcs:gs://<path>`; `{suite}` is replaced by the suite name with `-` for `_` |
| `SERVER_DIR`, `SERVER_CMD`, `SERVER_ARGS_DEFAULT` | for a policy server | where and how to start the server; `run_suite.sh` starts it, waits for `$SERVER_PORT`, passes `--port` to `EVAL_SCRIPT` and stops it at the end |

Arguments after the task list of `run_suite.sh` go to the evaluation script: `--suite`, `--seed`, and the model's
own options (OpenVLA: `--quant`, `--checkpoint`; π0.5: `--replan_steps`, `--tag`). Run the script with `--help` to
list them.

`configs/libero/published_results.json` holds the published success rates per model and suite, with their source;
`robot_policy_eval.libero.compare` reads it.

## Where results go
| Command | Writes |
|---|---|
| `scripts/lerobot/measure_train_speed.sh` | `results/<RUN_NAME>/train_speed.json` |
| `scripts/lerobot/train.sh` | `outputs/train/<RUN_NAME>/`, `results/<RUN_NAME>/train_summary.json` |
| `scripts/lerobot/evaluate.sh` | `outputs/eval/<RUN_NAME>[/<variant>]/seed_*/`, `results/<RUN_NAME>/eval_summary.json` |
| `scripts/lerobot/benchmark_latency.sh` | `results/<RUN_NAME>/latency.json` |
| `python -m robot_policy_eval.compare_evals` | `results/comparisons/<settings>/comparison.{md,json}` |
| `scripts/libero/run_suite.sh` | `outputs/libero_eval/<run>/` (per task: episodes, videos; `summary.json`, `summary.md`) |
| `python -m robot_policy_eval.libero.compare` | `results/libero/<runs>/comparison.{md,json}` |

Commands run through the `run` helper (`scripts/lib/common.sh`) are appended to `outputs/commands.log`.
