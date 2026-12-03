# Adding experiments, policies and models

Most work in this repository follows the same path: set up a model, run it, summarise the runs, compare them with
the published numbers or with each other, and write down what you found. The shared parts are already here. What
you write yourself is the part that is specific to your model or question.

| Step | Shared | You write |
|---|---|---|
| Environment and checkpoint | install helpers, `download_checkpoints.sh` | an install script for the new model |
| Running | `scripts/lerobot/` (train, evaluate), `scripts/libero/run_suite.sh` | a settings file; for a LIBERO model, a wrapper around its evaluation script |
| Summary | per-run summaries with 95% intervals | nothing |
| Comparison | `compare_evals` (LeRobot), `libero.compare` (LIBERO), with paired tests | nothing |
| Write-up | [a template](docs/templates/model_reproduction.md) | the text: what matched, what did not, and why |

Every setting is described in [docs/configuration.md](docs/configuration.md).

## Run an ablation

An ablation changes one thing and keeps everything else the same. Write a settings file that loads the baseline and
overrides one line. For example, a longer action horizon for Diffusion Policy on PushT:

```bash
# configs/pusht/diffusion_horizon32.env
source "$PROJ/configs/pusht/diffusion.env"
RUN_NAME=diffusion_pusht_horizon32
LABEL="Diffusion Policy, horizon 32"
POLICY_ARGS=("${POLICY_ARGS[@]/--policy.horizon=16/--policy.horizon=32}")
```

Training options that are not `--policy.*` arguments, such as the learning rate, go in `TRAIN_ARGS`. If the change
needs no retraining (a different sampler, fewer steps), add it to `EVAL_VARIANTS` in the baseline's settings file
instead. `evaluate.sh` then also evaluates the variant into `outputs/eval/<RUN_NAME>/<variant>/`, and
`python -m robot_policy_eval.compare_evals <RUN_NAME> <RUN_NAME>/<variant>` compares the two.

Check that it runs, then run it for real:

```bash
CFG=configs/pusht/diffusion_horizon32.env
PROFILE=quick OUT_DIR=/tmp/check/outputs RESULTS_DIR=/tmp/check/results bash scripts/lerobot/train.sh $CFG
bash scripts/lerobot/train.sh $CFG
bash scripts/lerobot/evaluate.sh $CFG
python -m robot_policy_eval.compare_evals baseline=diffusion_pusht horizon32=diffusion_pusht_horizon32
```

The last command compares each episode of the new setting with the same episode of the baseline and writes a table
to `results/comparisons/`. To see how much the result depends on the training seed, run `train.sh` and `evaluate.sh` again with
`TRAIN_SEED=2000` in front; the run is named `<RUN_NAME>_train_seed2000`.

Decide what result would confirm your idea before you look at the numbers, and keep the sample size in mind: with
150 episodes (3 seeds x 50), the 95% interval of a success rate is about +/- 8 points.

To compare against a released policy instead of one you trained, set `POLICY_PATH` to its Hugging Face id in a
settings file and run only `evaluate.sh`.

## Add a model on LIBERO

1. Add the authors' repository as a submodule in `third_party/`, an install script in `scripts/setup/`, and a file
   in `configs/libero/environments/` that activates its environment.
2. Write `scripts/libero/<model>_eval.py`. It runs the authors' evaluation code on one task without changing it,
   and wraps their model call with `recorder.timed` and `recorder.EpisodeRecorder` to record every episode. Copy
   `openvla_eval.py` if the model runs in the same process, or `pi05_eval.py` if it runs behind a policy server.
3. Add `configs/libero/models/<model>.env`: which environment and script to use, the checkpoint, and the server
   command if there is one. `run_suite.sh` and `download_checkpoints.sh` read this file, so they need no changes.
   Download the checkpoint with `bash scripts/setup/download_checkpoints.sh <model>`.
4. Add the paper's numbers to `configs/libero/published_results.json`.
5. Try two episodes first (`run_suite.sh <model> <model>_check 2 "0"`) to see the memory use and speed, then run
   the full suite.
6. Run `python -m robot_policy_eval.libero.compare <run> [<other runs>]`. It gives the published number next to
   yours, paired tests against other models, results per task, run time, and links to failed episodes: everything
   the [write-up template](docs/templates/model_reproduction.md) asks for.

## Add a LeRobot policy

Put it in `packages/lerobot_policy_<name>/`. LeRobot loads every installed package whose name starts with
`lerobot_policy_`. The flow-matching head in `packages/lerobot_policy_diffusion_fm/` is a small example: it reuses
Diffusion Policy and changes only the loss and the sampler.

To install it, add the package to `dependencies` in `pyproject.toml` and a line under `[tool.uv.sources]`:

```toml
lerobot-policy-<name> = { path = "packages/lerobot_policy_<name>", editable = true }
```

Then run `uv lock` and `bash scripts/setup/install_lerobot_env.sh`. A plain `pip install` does not last, because
the install script removes anything that is not in `uv.lock`. Use the policy with `--policy.type=<name>` in a
settings file.

## Add an experiment with extra steps

Some experiments need more than training, evaluation and a comparison, for example a sweep or a custom chart. Put
their scripts in `scripts/<benchmark>/<experiment>/`, with a `_setup.sh` that loads the experiment's settings
(`scripts/pusht/flow_matching/` is an example), and describe the experiment and its results in `docs/`.

A new benchmark follows the LIBERO layout: install scripts in `scripts/setup/`, one evaluation wrapper per model in
`scripts/<benchmark>/`, and the write-ups in `docs/<benchmark>/`.

## Conventions

- Name files after what they contain or do, not after a version or a step number.
- Long jobs must be safe to restart: skip work that is already finished. The helpers in `scripts/lib/` do this.
- Run commands through the `run` helper in `scripts/lib/common.sh`, which logs them to `outputs/commands.log`.
- Generate tables and reports from the run output with a script. Do not type numbers in by hand.
- Report success rates with a 95% interval, and compare settings run on the same episodes with a paired test
  (`robot_policy_eval.stats`).
- Do not edit code in `third_party/`. Wrap it instead, and if you had to pin a package version, say why in the
  install script.

## Tests

```bash
.venv/bin/python -m pytest
pre-commit install          # once, to lint and format every commit
```

The tests cover the shared code in `src/` and need no GPU, simulator or model weights. They run on every push with
Python 3.8 (the LIBERO environment) and 3.12 (the main environment). Add a test when you change shared code.
