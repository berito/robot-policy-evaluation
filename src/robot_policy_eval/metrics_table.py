#!/usr/bin/env python
"""Collect every evaluated policy into one table: metrics.csv and metrics.md.

Command line: python -m robot_policy_eval.metrics_table [RESULTS_DIR [OUT_DIR]]

Each policy has a directory results/<policy_id>/ with some of:
  meta.json           label, benchmark, source (trained here / Hub id and revision), external training info
  train_speed.json    measured throughput and planned steps (trained here)
  train_summary.json  final step, training wall time, peak GPU memory (trained here)
  eval_summary.json   per-episode aggregation over evaluation seeds
  latency.json        latency per action chunk, parameter count, inference memory
Missing files leave the cell as "n/a".
"""

import argparse
import csv
import json
import os


def policy_dirs(results_dir):
    """Every results/<policy_id>/ that holds an evaluation or a training summary, in name order."""
    found = []
    for name in sorted(os.listdir(results_dir)):
        d = os.path.join(results_dir, name)
        if os.path.isdir(d) and any(
            os.path.exists(os.path.join(d, f)) for f in ("eval_summary.json", "train_summary.json")
        ):
            found.append(name)
    return found


def load(d, name):
    p = os.path.join(d, name)
    if os.path.exists(p):
        with open(p) as f:
            return json.load(f)
    return None


def fmt_s(s):
    if s is None:
        return "n/a"
    h, m = divmod(int(s) // 60, 60)
    return f"{h} h {m:02d} min"


def row_for(results_dir, pid):
    d = os.path.join(results_dir, pid)
    if not os.path.isdir(d):
        return None
    meta = load(d, "meta.json") or {}
    sp = load(d, "train_speed.json") or {}
    tr = load(d, "train_summary.json") or {}
    ev = load(d, "eval_summary.json")
    la = load(d, "latency.json")
    lab, bench = (ev or {}).get("label") or pid, ""
    lat0 = la["results"][0] if la and la.get("results") else {}
    params = lat0.get("n_params") or sp.get("num_learnable_params")
    if tr:
        steps = (
            f"{tr['final_step']} (batch {tr['batch_size']}"
            + (f" x {tr['grad_accum']} accum" if tr.get("grad_accum", 1) > 1 else "")
            + ")"
        )
        wall = fmt_s(tr.get("train_wall_s"))
        mem_train = tr.get("peak_gpu_mib_nvidia_smi")
    else:
        steps = meta.get("training_steps_note", "not trained here")
        wall = meta.get("training_time_note", "n/a")
        mem_train = None
    r = {
        "policy": meta.get("label", lab),
        "benchmark": meta.get("benchmark", bench),
        "parameters_M": f"{params / 1e6:.0f}" if params else "n/a",
        "training_steps": steps,
        "training_wall_time": wall,
        "peak_gpu_mem_train_MiB": mem_train if mem_train else "n/a",
        "peak_gpu_mem_eval_MiB": (ev or {}).get("peak_gpu_mib_nvidia_smi") or "n/a",
        "latency_ms_per_chunk": f"{lat0['latency_ms_median']:.1f} (p90 {lat0['latency_ms_p90']:.1f})"
        if lat0
        else "n/a",
        "actions_per_chunk_executed": lat0.get("n_action_steps", "n/a") if lat0 else "n/a",
    }
    if ev:
        lo, hi = ev["wilson95"]
        r["success_rate"] = f"{100 * ev['success']:.1f}% ({ev['n_success']}/{ev['n_episodes']})"
        r["wilson95"] = f"{100 * lo:.1f} to {100 * hi:.1f}%"
        seeds = ", ".join(f"{100 * s['success']:.0f}" for s in ev["per_seed"])
        r["per_seed_success"] = f"{seeds} (sd {100 * ev['seed_sd']:.1f} pp)"
        r["avg_max_reward"] = f"{ev['avg_max_reward']:.3f}" if ev.get("avg_max_reward") is not None else "n/a"
    else:
        r.update(success_rate="n/a", wilson95="n/a", per_seed_success="n/a", avg_max_reward="n/a")
    return r


COLUMNS = [
    ("policy", "Policy"),
    ("benchmark", "Benchmark"),
    ("parameters_M", "Params (M)"),
    ("training_steps", "Training steps"),
    ("training_wall_time", "Training wall time"),
    ("peak_gpu_mem_train_MiB", "Peak GPU mem, train (MiB)"),
    ("peak_gpu_mem_eval_MiB", "Peak GPU mem, eval (MiB)"),
    ("latency_ms_per_chunk", "Latency per chunk, ms (median)"),
    ("actions_per_chunk_executed", "Actions executed per chunk"),
    ("success_rate", "Success (k/n)"),
    ("wilson95", "95% Wilson CI"),
    ("per_seed_success", "Per-seed success %"),
    ("avg_max_reward", "Avg max reward"),
]


def build(results_dir, out_dir=None, policies=None):
    """Rows for every policy found under results_dir; writes metrics.csv and metrics.md to out_dir (default results_dir)."""
    out_dir = out_dir or results_dir
    rows = [r for r in (row_for(results_dir, p) for p in (policies or policy_dirs(results_dir))) if r]
    columns = [(c, h) for c, h in COLUMNS if c != "benchmark" or any(r.get("benchmark") for r in rows)]
    with open(os.path.join(out_dir, "metrics.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=[c for c, _ in columns])
        w.writeheader()
        for r in rows:
            w.writerow({c: r.get(c, "") for c, _ in columns})
    md = ["| " + " | ".join(h for _, h in columns) + " |", "|" + "---|" * len(columns)]
    for r in rows:
        md.append("| " + " | ".join(str(r.get(c, "")) for c, _ in columns) + " |")
    text = "\n".join(md) + "\n"
    with open(os.path.join(out_dir, "metrics.md"), "w") as f:
        f.write(text)
    return text


def main(argv=None):
    p = argparse.ArgumentParser(description="Collect every evaluated policy under RESULTS_DIR into metrics.csv/md.")
    p.add_argument("results_dir", nargs="?", default=os.environ.get("RESULTS_DIR", "results"))
    p.add_argument("out_dir", nargs="?", default=None, help="where to write (default: results_dir)")
    a = p.parse_args(argv)
    print(build(a.results_dir, a.out_dir))


if __name__ == "__main__":
    main()
