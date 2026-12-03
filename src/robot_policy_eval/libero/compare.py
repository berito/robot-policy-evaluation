"""Compare LIBERO runs (folders made by scripts/libero/run_suite.sh) with each other and with the published numbers.

    python -m robot_policy_eval.libero.compare RUN [RUN ...] [--out DIR] [--suite SUITE]

RUN is a run folder, or a run name under $OUT_DIR/libero_eval/; LABEL=RUN1,RUN2,... pools several runs of one setting
(e.g. one per seed) into one row, paired with another group run by run in the order given. Writes comparison.md and comparison.json to DIR
(default: $RESULTS_DIR/libero/<run>_vs_<run>...):
  * per run: success with a 95% Wilson interval, the published number (configs/libero/published_results.json) and
    whether it lies inside our interval, time per model call, actions per call, peak GPU memory;
  * per pair of runs: an exact McNemar test over the episodes both ran. Trial i of task t starts from LIBERO's fixed
    initial state i for every model, so episode (t, i) is the same starting scene in both runs;
  * per task: success of every run.
Only finished tasks (with task_result.json) are counted. Standard library only.
"""

import argparse
import itertools
import json
import os
import pathlib

from robot_policy_eval.libero.summary import load_run, peak_gpu_mib
from robot_policy_eval.stats import mcnemar_exact, wilson

REPO = pathlib.Path(__file__).resolve().parents[3]
PUBLISHED = REPO / "configs" / "libero" / "published_results.json"
TASKS_PER_SUITE = 10


def _shown_path(path):
    """Path relative to the repository when inside it, so result files carry no machine-specific paths."""
    try:
        return str(pathlib.Path(path).resolve().relative_to(REPO))
    except ValueError:
        return str(path)


def resolve_run(name_or_path):
    p = pathlib.Path(name_or_path)
    if p.is_dir():
        return p
    q = pathlib.Path(os.environ.get("OUT_DIR", str(REPO / "outputs"))) / "libero_eval" / name_or_path
    if q.is_dir():
        return q
    raise SystemExit("no run folder %s (nor %s)" % (name_or_path, q))


def describe_run(group, default_suite, published):
    """One row of the comparison. group: (label, [run folders]); several folders (e.g. one per seed) are pooled.

    Episodes are keyed by (position of the run in its group, task, trial): trial i starts from LIBERO's fixed initial
    state i, so two groups are paired run by run, in the order given.
    """
    label, run_dirs = group
    tasks, outcomes, descriptions, calls, steps, per_task, failures = [], {}, {}, [], 0, {}, {}
    for j, run_dir in enumerate(run_dirs):
        run_tasks, eps = load_run(run_dir)
        if not run_tasks:
            raise SystemExit("%s has no finished task (no task_*/task_result.json)" % run_dir)
        tasks += run_tasks
        for e in eps:
            outcomes[(j, e["task_id"], e["episode"])] = bool(e["success"])
            descriptions[(j, e["task_id"], e["episode"])] = e.get("task")
            calls += e["call_ms_all"]
            steps += e["policy_steps"]
            if not e["success"] and e.get("video"):
                video = pathlib.Path(run_dir) / ("task_%02d" % e["task_id"]) / "videos" / e["video"]
                failures.setdefault(e["task_id"], []).append(str(video.resolve()))
        for t in run_tasks:
            k0, n0, _ = per_task.get(t["task_id"], (0, 0, None))
            per_task[t["task_id"]] = (k0 + t["successes"], n0 + t["episodes"], t.get("task"))
    models = sorted({t.get("model", "unknown") for t in tasks})
    suites = sorted({t.get("suite") or default_suite for t in tasks})
    if len(models) > 1 or len(suites) > 1:
        raise SystemExit("%s pools different models or suites: %s %s" % (label, models, suites))
    model, suite = models[0], suites[0]
    n = sum(t["episodes"] for t in tasks)
    k = sum(t["successes"] for t in tasks)
    lo, hi = wilson(k, n)
    ref = published.get(model, {}).get(suite)
    return {
        "run": label,
        "path": [_shown_path(d) for d in run_dirs],
        "runs_pooled": len(run_dirs),
        "seeds": sorted({t.get("seed") for t in tasks if t.get("seed") is not None}),
        "model": model,
        "suite": suite,
        "suite_recorded": all(t.get("suite") for t in tasks),
        "tasks_done": len(per_task),
        "episodes": n,
        "successes": k,
        "success_rate": k / n if n else None,
        "ci95": [lo, hi],
        "published": ref,
        "published_inside_ci95": (lo <= ref["success"] <= hi) if ref else None,
        "model_call_ms_mean": sum(calls) / len(calls) if calls else None,
        # the median is what the table shows: the first call of a run can include compilation (π0.5: ~1 s more)
        "model_call_ms_median": sorted(calls)[len(calls) // 2] if calls else None,
        "actions_per_model_call": steps / len(calls) if calls else None,
        "peak_gpu_mib_whole_gpu": max(peak_gpu_mib(d) for d in run_dirs),
        "wall_time_h": sum(t.get("wall_time_s", 0) for t in tasks) / 3600.0,
        "failure_videos": failures,
        "per_task": per_task,
        "outcomes": outcomes,
        "descriptions": descriptions,
    }


def compare_pair(a, b):
    keys = set(a["outcomes"]) & set(b["outcomes"])
    mismatched = sorted(k for k in keys if a["descriptions"][k] != b["descriptions"][k])
    if a["suite"] != b["suite"] or mismatched:
        return {"a": a["run"], "b": b["run"], "comparable": False, "reason": "different suites or task descriptions"}
    only_a, only_b, p = mcnemar_exact(a["outcomes"], b["outcomes"])
    n = len(keys)
    rate_a = sum(a["outcomes"][k] for k in keys) / n if n else None
    rate_b = sum(b["outcomes"][k] for k in keys) / n if n else None
    return {
        "a": a["run"],
        "b": b["run"],
        "comparable": True,
        "shared_episodes": n,
        "success_a": rate_a,
        "success_b": rate_b,
        "difference": (rate_a - rate_b) if n else None,
        "only_a_succeeds": only_a,
        "only_b_succeeds": only_b,
        "p_exact_mcnemar": p,
        "difference_supported": p < 0.05,
    }


def _pct(x, digits=1):
    return "-" if x is None else "%.*f%%" % (digits, 100 * x)


def render_markdown(runs, pairs, command, out_dir="."):
    out = [
        "# LIBERO comparison",
        "",
        "Generated by `%s` from the run folders. Success rates come with a 95%% Wilson interval; two runs are"
        " compared episode by episode (same task, same initial state) with an exact McNemar test." % command,
        "",
        "## Success",
        "",
        "| Model | Run | Suite | Published | Ours | 95% interval | Published inside our interval | Tasks finished"
        " | Time per model call (median) | Actions per call | Peak GPU memory | Run time |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in runs:
        ref = r["published"]
        out.append(
            "| %s | %s | %s%s | %s | %s (%d/%d) | %s to %s | %s | %d/%d | %s | %s | %s | %.1f h |"
            % (
                r["model"],
                r["run"],
                r["suite"],
                "" if r["suite_recorded"] else " (assumed)",
                ref["text"] if ref else "-",
                _pct(r["success_rate"]),
                r["successes"],
                r["episodes"],
                _pct(r["ci95"][0], 0),
                _pct(r["ci95"][1], 0),
                "-" if r["published_inside_ci95"] is None else ("yes" if r["published_inside_ci95"] else "**no**"),
                r["tasks_done"],
                TASKS_PER_SUITE,
                "%.0f ms" % r["model_call_ms_median"] if r["model_call_ms_median"] else "-",
                "%.1f" % r["actions_per_model_call"] if r["actions_per_model_call"] else "-",
                "%.1f GB" % (r["peak_gpu_mib_whole_gpu"] / 1024) if r["peak_gpu_mib_whole_gpu"] else "-",
                r["wall_time_h"],
            )
        )
    if any(r["tasks_done"] < TASKS_PER_SUITE for r in runs):
        out += [
            "",
            "Runs with fewer than %d finished tasks are partial: their rate covers only those tasks." % TASKS_PER_SUITE,
        ]
    if pairs:
        out += [
            "",
            "## Paired comparison",
            "",
            "| A | B | Shared episodes | A success | B success | A − B | Only A succeeds | Only B succeeds"
            " | McNemar p | Reading |",
            "|---|---|---|---|---|---|---|---|---|---|",
        ]
        for c in pairs:
            if not c["comparable"]:
                out.append("| %s | %s | not comparable: %s |%s" % (c["a"], c["b"], c["reason"], " - |" * 7))
                continue
            out.append(
                "| %s | %s | %d | %s | %s | %+.1f points | %d | %d | %.3g | %s |"
                % (
                    c["a"],
                    c["b"],
                    c["shared_episodes"],
                    _pct(c["success_a"]),
                    _pct(c["success_b"]),
                    100 * c["difference"] if c["shared_episodes"] else 0.0,
                    c["only_a_succeeds"],
                    c["only_b_succeeds"],
                    c["p_exact_mcnemar"],
                    "difference supported (p < 0.05)" if c["difference_supported"] else "no difference shown",
                )
            )
    task_ids = sorted(set(t for r in runs for t in r["per_task"]))
    out += ["", "## Per task", "", "| Task | " + " | ".join(r["run"] for r in runs) + " |"]
    out.append("|---|" + "---|" * len(runs))
    for t in task_ids:
        text = next((r["per_task"][t][2] for r in runs if t in r["per_task"] and r["per_task"][t][2]), "")
        cells = []
        for r in runs:
            if t in r["per_task"]:
                k, n, _ = r["per_task"][t]
                cells.append("%d/%d" % (k, n))
            else:
                cells.append("-")
        out.append("| %d %s | %s |" % (t, text, " | ".join(cells)))
    out += [
        "",
        "## Where each model fails",
        "",
        "The three tasks with the lowest success, and videos of failed episodes:",
        "",
    ]
    for r in runs:
        worst = sorted(r["per_task"].items(), key=lambda kv: (kv[1][0] / max(kv[1][1], 1), kv[0]))[:3]
        out.append("**%s**" % r["run"])
        out.append("")
        for t, (k, n, text) in worst:
            videos = r["failure_videos"].get(t, [])
            shown = (
                ", ".join("[%s](%s)" % (pathlib.Path(v).name, os.path.relpath(v, str(out_dir))) for v in videos[:3])
                or "no failures"
            )
            out.append("- task %d, %s: %d/%d. %s" % (t, text, k, n, shown))
        out.append("")
    return "\n".join(out).rstrip("\n") + "\n"


def as_group(item):
    """A run folder, or (label, [run folders]) for several runs of one setting (e.g. seeds) pooled into one row."""
    if isinstance(item, tuple):
        return item[0], [pathlib.Path(d) for d in item[1]]
    return pathlib.Path(item).name, [pathlib.Path(item)]


def compare(runs, out_dir, default_suite="libero_spatial", command="compare"):
    """runs: run folders and/or (label, [run folders]) groups. Writes comparison.md and comparison.json to out_dir."""
    published = json.loads(PUBLISHED.read_text()) if PUBLISHED.exists() else {}
    runs = [describe_run(as_group(r), default_suite, published) for r in runs]
    pairs = [compare_pair(a, b) for a, b in itertools.combinations(runs, 2)]
    out = pathlib.Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "comparison.md").write_text(render_markdown(runs, pairs, command, out.resolve()))
    public = [
        {k: v for k, v in r.items() if k not in ("outcomes", "descriptions", "per_task", "failure_videos")}
        for r in runs
    ]
    for r, p in zip(runs, public):
        p["failure_videos"] = {t: [_shown_path(v) for v in vs] for t, vs in r["failure_videos"].items()}
    for r, p in zip(runs, public):
        p["per_task"] = [
            {"task_id": t, "task": d, "successes": k, "episodes": n} for t, (k, n, d) in sorted(r["per_task"].items())
        ]
    (out / "comparison.json").write_text(json.dumps({"runs": public, "pairs": pairs}, indent=2))
    return runs, pairs


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument(
        "runs",
        nargs="+",
        help="run folder or name under $OUT_DIR/libero_eval/; LABEL=RUN1,RUN2,... pools several runs (e.g. seeds)",
    )
    p.add_argument("--out", help="output folder (default: $RESULTS_DIR/libero/<run>_vs_<run>...)")
    p.add_argument("--suite", default="libero_spatial", help="suite of runs that did not record it")
    a = p.parse_args(argv)
    groups = []
    for spec in a.runs:
        label, _, names = spec.rpartition("=")
        dirs = [resolve_run(r) for r in names.split(",")]
        groups.append((label or dirs[0].name, dirs))
    out = a.out or os.path.join(
        os.environ.get("RESULTS_DIR", str(REPO / "results")), "libero", "_vs_".join(g[0] for g in groups)
    )
    command = "python -m robot_policy_eval.libero.compare " + " ".join(a.runs)
    compare(groups, out, a.suite, command)
    print((pathlib.Path(out) / "comparison.md").read_text())
    print("written to", _shown_path(out))


if __name__ == "__main__":
    main()
