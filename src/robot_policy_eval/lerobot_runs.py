#!/usr/bin/env python
"""Bookkeeping for LeRobot runs: training-log parsing, step budgeting, evaluation aggregation, video selection.

Command line: python -m robot_policy_eval.lerobot_runs {speed,aggregate,select-demo} ...

Every number written by this module is computed from a log file or an eval_info.json produced by
lerobot-train / lerobot-eval. Nothing is filled in by hand.
"""

import argparse
import datetime as dt
import glob
import json
import os
import re
import statistics
import sys
import tempfile

from robot_policy_eval.stats import wilson

STEP_RE = re.compile(
    r"INFO (\d{4}-\d\d-\d\d \d\d:\d\d:\d\d) \S+ step:([0-9.]+[KMB]?) .*?loss:([0-9.eE+-]+)(?: .*?grdn:([0-9.eE+-]+))?(?: .*?lr:([0-9.eE+-]+))?"
)
# tqdm progress prefix on the same line, e.g. "41300/50000 [" (count is relative to the current segment).
TQDM_RE = re.compile(r"\|\s*(\d+)/(\d+) \[")
MEM_RE = re.compile(r"mem_gb:([0-9.]+)")


def repo_relative(obj):
    """Paths inside the repository (env.sh sets PROJ) become relative to it, so result files carry no machine paths."""
    root = os.environ.get("PROJ", "").rstrip("/")
    if not root:
        return obj
    if isinstance(obj, str):
        return obj[len(root) + 1 :] if obj.startswith(root + "/") else obj
    if isinstance(obj, dict):
        return {k: repo_relative(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [repo_relative(v) for v in obj]
    return obj


def repo_path(p):
    """Inverse of repo_relative: an absolute path for a path stored relative to the repository."""
    return os.path.join(os.environ.get("PROJ", ""), p)


def write_json(path, obj):
    obj = repo_relative(obj)
    d = os.path.dirname(os.path.abspath(path))
    os.makedirs(d, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=d, prefix=".tmp.")
    with os.fdopen(fd, "w") as f:
        json.dump(obj, f, indent=2)
    os.replace(tmp, path)


def read_json(path):
    with open(path) as f:
        return json.load(f)


def _big(v):
    mult = {"K": 1e3, "M": 1e6, "B": 1e9}.get(v[-1], 1)
    return int(float(v.rstrip("KMB")) * mult)


def parse_train_log(path):
    """Return a list of dicts (time, step, loss, grad_norm, lr, mem_gb) for each periodic log line.

    lerobot prints the step rounded ("step:41K"), so the exact step is taken from the tqdm counter
    on the same line. tqdm counts from 0 in every resumed segment with total = remaining steps, so
    absolute step = count + (planned steps - segment total); planned steps = total of the first
    (fresh) segment. Later lines for a step replace earlier ones (a resumed segment can repeat steps).
    """
    rows = {}
    planned = None
    with open(path, errors="replace") as f:
        for raw in f:
            for line in raw.split("\r"):
                m = STEP_RE.search(line)
                if not m:
                    continue
                step = _big(m.group(2))
                t = TQDM_RE.search(line)
                if t:
                    n, total = int(t.group(1)), int(t.group(2))
                    if planned is None:
                        planned = total
                    exact = n + (planned - total)
                    if abs(exact - step) <= max(1000, 0.05 * step):  # agrees with the rounded value
                        step = exact
                mm = MEM_RE.search(line)
                rows[step] = {
                    "time": m.group(1),
                    "step": step,
                    "loss": float(m.group(3)),
                    "grad_norm": float(m.group(4)) if m.group(4) else None,
                    "lr": float(m.group(5)) if m.group(5) else None,
                    "mem_gb": float(mm.group(1)) if mm else None,
                }
    return [rows[k] for k in sorted(rows)]


def _t(s):
    return dt.datetime.strptime(s, "%Y-%m-%d %H:%M:%S")


def cmd_speed(a):
    """Measure training throughput from a short run's log and size the full run to fit the cap."""
    rows = [r for r in parse_train_log(a.log) if r["step"] >= a.skip]
    if len(rows) < 2:
        sys.exit(f"not enough log lines after step {a.skip} in {a.log}")
    dt_s = (_t(rows[-1]["time"]) - _t(rows[0]["time"])).total_seconds()
    rate = (rows[-1]["step"] - rows[0]["step"]) / dt_s
    budget_steps = rate * a.cap_s * a.safety
    steps = int(budget_steps // a.round_to * a.round_to)
    steps = max(steps, a.round_to)
    # Checkpoint every 1000 steps or every 15 minutes of training, whichever comes first.
    per_15min = int(rate * 900 // 100 * 100)
    save_freq = max(100, min(1000, per_15min))
    out = {
        "measured_steps": [rows[0]["step"], rows[-1]["step"]],
        "measured_seconds": dt_s,
        "steps_per_s": rate,
        "cap_s": a.cap_s,
        "safety_factor": a.safety,
        "planned_steps": steps,
        "save_freq": save_freq,
        "peak_mem_gb_torch": max((r["mem_gb"] or 0) for r in rows),
        "log": a.log,
    }
    out.update(json.loads(a.extra) if a.extra else {})
    write_json(a.out, out)
    print(json.dumps(out, indent=2))


def cmd_lastline(a):
    """One-line summary of the latest periodic training log line (for status pages)."""
    try:
        rows = parse_train_log(a.log)
    except FileNotFoundError:
        rows = []
    if not rows:
        print("no training log line yet")
        return
    r = rows[-1]
    print(f"step {r['step']}  loss {r['loss']:.4f}  lr {r['lr']}  mem_gb {r['mem_gb']}  (logged {r['time']})")


def load_eval(path):
    """Flatten an eval_info.json into a list of per-episode dicts (task group, task id, success, max_reward)."""
    info = read_json(path)
    eps = []
    if "per_episode" in info:  # single-task layout
        for e in info["per_episode"]:
            eps.append({"group": "all", "task": 0, **e})
    for key in ("per_task",):
        if key in info:
            for t in info[key]:
                metrics = t.get("metrics", t)
                group = t.get("task_group", "all")
                tid = t.get("task_id", 0)
                succ = metrics.get("successes", [])
                mr = metrics.get("max_rewards", [None] * len(succ))
                vids = metrics.get("video_paths", [])
                for i, s in enumerate(succ):
                    eps.append(
                        {
                            "group": group,
                            "task": tid,
                            "episode_ix": i,
                            "success": bool(s),
                            "max_reward": mr[i] if i < len(mr) else None,
                            "video": vids[i] if i < len(vids) else None,
                        }
                    )
    if not eps:
        raise ValueError(f"no per-episode data found in {path}; keys: {list(info)}")
    return info, eps


def aggregate(paths):
    per_seed = []
    all_eps = []
    eval_s = 0.0
    for p in sorted(paths):
        info, eps = load_eval(p)
        k = sum(e["success"] for e in eps)
        n = len(eps)
        mrs = [e["max_reward"] for e in eps if e.get("max_reward") is not None]
        seed = os.path.basename(os.path.dirname(p))
        per_seed.append(
            {
                "run": seed,
                "n": n,
                "k": k,
                "success": k / n,
                "avg_max_reward": statistics.fmean(mrs) if mrs else None,
                "path": p,
            }
        )
        all_eps.extend(eps)
        ov = info.get("overall") or info.get("aggregated") or {}
        eval_s += float(ov.get("eval_s", 0) or 0)
    k = sum(e["success"] for e in all_eps)
    n = len(all_eps)
    lo, hi = wilson(k, n)
    rates = [s["success"] for s in per_seed]
    mrs = [e["max_reward"] for e in all_eps if e.get("max_reward") is not None]
    per_task = {}
    for e in all_eps:
        key = f"{e['group']}_{e['task']}"
        d = per_task.setdefault(key, {"k": 0, "n": 0})
        d["k"] += int(e["success"])
        d["n"] += 1
    return {
        "n_episodes": n,
        "n_success": k,
        "success": k / n if n else float("nan"),
        "wilson95": [lo, hi],
        "per_seed": per_seed,
        "seed_mean": statistics.fmean(rates) if rates else None,
        "seed_sd": statistics.stdev(rates) if len(rates) > 1 else 0.0,
        "seed_min": min(rates) if rates else None,
        "seed_max": max(rates) if rates else None,
        "avg_max_reward": statistics.fmean(mrs) if mrs else None,
        "per_task": per_task,
        "eval_s_total": eval_s,
    }


def cmd_aggregate(a):
    paths = []
    for g in a.evals:
        paths.extend(glob.glob(g))
    if not paths:
        sys.exit(f"no eval_info.json matched {a.evals}")
    out = aggregate(paths)
    out["label"] = a.label
    peak = 0
    for g in a.gpu or []:
        for f in glob.glob(g):
            for line in open(f):
                try:
                    peak = max(peak, int(line.split(",")[1]))
                except (IndexError, ValueError):
                    pass
    out["peak_gpu_mib_nvidia_smi"] = peak or None
    write_json(a.out, out)
    print(json.dumps({k: v for k, v in out.items() if k != "per_task"}, indent=2))


def cmd_select_demo(a):
    """Pick rendered episodes that succeeded and that failed, from one or more eval output dirs."""
    picks = {"success": [], "failure": []}
    for d in sorted(glob.glob(a.evals)):
        info, eps = load_eval(os.path.join(d, "eval_info.json"))
        vids = info.get("video_paths") or []
        if not vids:
            # multi-task layout: per-task video paths are attached to each episode
            for e in eps:
                if e.get("video") and os.path.exists(e["video"]):
                    picks["success" if e["success"] else "failure"].append(
                        {
                            "video": e["video"],
                            "max_reward": e.get("max_reward"),
                            "run": d,
                            "task": f"{e['group']}_{e['task']}",
                            "episode_ix": e.get("episode_ix"),
                        }
                    )
            continue
        for i, v in enumerate(vids):
            if i >= len(eps):
                break
            e = eps[i]
            vp = v if os.path.isabs(v) else os.path.join(os.getcwd(), v)
            if not os.path.exists(vp):
                continue
            picks["success" if e["success"] else "failure"].append(
                {
                    "video": vp,
                    "max_reward": e.get("max_reward"),
                    "run": d,
                    "task": f"{e['group']}_{e['task']}",
                    "episode_ix": e.get("episode_ix", i),
                    "seed": e.get("seed"),
                }
            )

    # Prefer variety across tasks, then order failures by max reward (lowest first shows clear misses,
    # the highest shows a near miss).
    def spread(lst, n):
        out, seen = [], set()
        for x in lst:
            if x["task"] not in seen:
                out.append(x)
                seen.add(x["task"])
            if len(out) == n:
                return out
        for x in lst:
            if x not in out:
                out.append(x)
            if len(out) == n:
                break
        return out

    fails = sorted(picks["failure"], key=lambda x: (x["max_reward"] is None, x["max_reward"] or 0))
    if len(fails) >= 2:
        fails = [fails[0], fails[-1]] + fails[1:-1]
    sel = {
        "success": spread(picks["success"], a.n),
        "failure": spread(fails, a.n),
        "available": {k: len(v) for k, v in picks.items()},
    }
    write_json(a.out, sel)
    print(json.dumps(sel, indent=2))


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    s = sp.add_parser("speed")
    s.add_argument("--log", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--cap_s", type=float, required=True)
    s.add_argument("--safety", type=float, default=0.85)
    s.add_argument("--skip", type=int, default=100)
    s.add_argument("--round_to", type=int, default=1000)
    s.add_argument("--extra", default="")
    s.set_defaults(fn=cmd_speed)
    s = sp.add_parser("lastline")
    s.add_argument("--log", required=True)
    s.set_defaults(fn=cmd_lastline)
    s = sp.add_parser("aggregate")
    s.add_argument("--evals", nargs="+", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--label", default="")
    s.add_argument("--gpu", nargs="*", help="nvidia-smi CSV files sampled during the evaluations")
    s.set_defaults(fn=cmd_aggregate)
    s = sp.add_parser("select-demo")
    s.add_argument("--evals", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--n", type=int, default=2)
    s.set_defaults(fn=cmd_select_demo)
    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
