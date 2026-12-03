"""Summarize one LIBERO run folder (made by scripts/libero/run_suite.sh): per-task and overall success with 95% Wilson
intervals, model-call latency, control rate, peak GPU memory. Writes summary.json and summary.md in the folder.
Standard library only, so it runs with any Python 3:  python -m robot_policy_eval.libero.summary RUN_DIR
"""

import argparse
import csv
import json
import pathlib

from robot_policy_eval.stats import wilson


def load_run(run_dir):
    """Finished tasks of a run (task_result.json) and their episodes (episodes.jsonl), in task order.

    Only tasks with a task_result.json count: a task that is still running or crashed is left out.
    """
    run = pathlib.Path(run_dir)
    tasks, eps = [], []
    for result in sorted(run.glob("task_*/task_result.json")):
        tasks.append(json.loads(result.read_text()))
        episodes_file = result.parent / "episodes.jsonl"
        if episodes_file.exists():
            eps.extend(json.loads(line) for line in episodes_file.read_text().splitlines() if line)
    return tasks, eps


def peak_gpu_mib(run_dir):
    """Highest whole-GPU memory use (MiB) in the run's gpu_memory.csv (nvidia-smi samples), 0 if not recorded."""
    peak = 0
    gpu_csv = pathlib.Path(run_dir) / "gpu_memory.csv"
    if gpu_csv.exists():
        for row in csv.reader(gpu_csv.open()):
            try:
                peak = max(peak, int(row[1]))
            except (IndexError, ValueError):
                pass
    return peak


def main(run_dir):
    run = pathlib.Path(run_dir)
    tasks, eps = load_run(run)
    n = sum(t["episodes"] for t in tasks)
    k = sum(t["successes"] for t in tasks)
    calls = [x for e in eps for x in e["call_ms_all"]]
    peak = peak_gpu_mib(run)
    lo, hi = wilson(k, n)
    mean_ms = sum(calls) / len(calls) if calls else None
    steps = sum(e["policy_steps"] for e in eps)
    wall = sum(t["wall_time_s"] for t in tasks)
    s = {
        "run": run.name,
        "tasks_done": len(tasks),
        "episodes": n,
        "successes": k,
        "success_rate": k / n if n else None,
        "ci95": [lo, hi],
        "model_call_ms_mean": mean_ms,
        "model_call_ms_median": sorted(calls)[len(calls) // 2] if calls else None,
        "actions_per_model_call": steps / len(calls) if calls else None,
        # time per executed action, model only (env stepping excluded): what control rate the model alone allows
        "model_only_control_hz": steps / (sum(calls) / 1000.0) if sum(calls) > 0 else None,
        "wall_time_h": wall / 3600.0,
        "peak_gpu_mib_whole_gpu": peak,
        "per_task": [
            {
                k2: t.get(k2)
                for k2 in (
                    "task_id",
                    "task",
                    "episodes",
                    "successes",
                    "success_rate",
                    "call_ms_mean",
                    "server_infer_ms_mean",
                    "torch_peak_alloc_mib",
                )
            }
            for t in tasks
        ],
    }
    (run / "summary.json").write_text(json.dumps(s, indent=2))
    lines = [
        "# %s" % run.name,
        "",
        "Success: **%d / %d = %.1f%%** (95%% CI %.1f to %.1f)" % (k, n, 100 * k / max(n, 1), 100 * lo, 100 * hi),
        "",
        "Model call: mean %s ms, median %s ms; %s actions per call; model-only control rate %s Hz; peak GPU %d MiB; wall %.2f h"
        % (
            "%.0f" % mean_ms if mean_ms else "-",
            "%.0f" % s["model_call_ms_median"] if calls else "-",
            "%.1f" % s["actions_per_model_call"] if calls else "-",
            "%.1f" % s["model_only_control_hz"] if s["model_only_control_hz"] else "-",
            peak,
            s["wall_time_h"],
        ),
        "",
        "| task | success | rate | 95% CI | call ms |",
        "|---|---|---|---|---|",
    ]
    for t in tasks:
        a, b = wilson(t["successes"], t["episodes"])
        lines.append(
            "| %d %s | %d/%d | %.0f%% | %.0f–%.0f | %s |"
            % (
                t["task_id"],
                t["task"],
                t["successes"],
                t["episodes"],
                100 * (t["success_rate"] or 0),
                100 * a,
                100 * b,
                "%.0f" % t["call_ms_mean"] if t.get("call_ms_mean") else "-",
            )
        )
    (run / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines[:5]))
    return s


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Summarize one LIBERO run folder into summary.json and summary.md.")
    ap.add_argument("run_dir")
    main(ap.parse_args().run_dir)
