# <Model> on <benchmark>

<!-- How to use this template: copy it to docs/<benchmark>/<model>.md, fill in each section and delete the comments.
     Numbers come from the generated comparison.md (python -m robot_policy_eval.libero.compare ...), not from
     memory. docs/libero/evaluation_protocol.md is a filled-in example of the setup sections. -->

One or two sentences: which model and checkpoint, and what you wanted to find out.

## Source

| | |
|---|---|
| Paper | <title, year, link> |
| Code | `third_party/<repo>`, commit `<hash>` |
| Evaluation script | `<path in their repo>`, run unchanged |
| Checkpoint | `<Hub id or bucket path>` |
| Published result | <number +/- spread>, <seeds and episodes>, <where in the paper> |

## The model in brief

What it sees (cameras, robot state, language), how it outputs actions (tokens, regression, diffusion, flow
matching), how many actions it predicts and executes per call, and its size.

## Running it

The GPU it ran on, memory, time per model call and total run time, from the comparison table. Say if anything had to change to fit,
such as a lower precision, and why.

## Same as the published setup

| Setting | Paper | Ours |
|---|---|---|
| | | |

## Different from the published setup

| Difference | Why | Expected effect |
|---|---|---|
| | | |

## Result

<!-- Paste the success row(s) from comparison.md. -->

Is the published number inside our 95% interval? If not, which difference above could explain it, and how would
you check? Say plainly when a difference is not proven.

## Where it fails

The weakest tasks and what the failure videos show (both listed in comparison.md).

## How to run it

```bash
bash scripts/setup/install_<model>.sh
bash scripts/setup/download_checkpoints.sh <model>
bash scripts/libero/run_suite.sh <model> <run name> 50 "0 1 2 3 4 5 6 7 8 9" --seed 7
python -m robot_policy_eval.libero.compare <run name> [<other runs>]
```
