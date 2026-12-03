#!/usr/bin/env python
"""Draw the PushT Diffusion Policy results as one PNG (4 panels).

Reads results/diffusion_pusht/{eval_summary,sweep_summary,latency}.json and writes
results/diffusion_pusht/results_charts.png. Error bars are 95% Wilson intervals (50 episodes each).
"""

import json
import math
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJ = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
RES = os.path.join(os.environ.get("RESULTS_DIR", os.path.join(PROJ, "results")), "diffusion_pusht")
BLUE, DEFAULT, INK, INK2, GRID = "#257de0", "#0e3d7e", "#191919", "#666666", "#e6e6e6"

ev = json.load(open(os.path.join(RES, "eval_summary.json")))
sw = json.load(open(os.path.join(RES, "sweep_summary.json")))
lat = json.load(open(os.path.join(RES, "latency.json")))["results"]

plt.rcParams.update(
    {
        "font.size": 10,
        "axes.edgecolor": INK2,
        "axes.labelcolor": INK,
        "xtick.color": INK2,
        "ytick.color": INK2,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)


def pct(x):
    return 100 * x


def dots(ax, xs, entries, default_x):
    for x, e in zip(xs, entries):
        lo, hi = e["wilson95"]
        c = DEFAULT if x == default_x else BLUE
        ax.errorbar(
            [x],
            [pct(e["success"])],
            yerr=[[pct(e["success"] - lo)], [pct(hi - e["success"])]],
            fmt="o",
            ms=8,
            color=c,
            ecolor=c,
            elinewidth=2,
            capsize=4,
        )
        ax.annotate(
            f"{pct(e['success']):.0f}%",
            (x, pct(hi)),
            textcoords="offset points",
            xytext=(0, 5),
            ha="center",
            color=INK,
            fontsize=9,
        )


def style(ax, title, xlabel, ylabel="Success rate (%)", ylim=(0, 100)):
    ax.set_title(title, loc="left", color=INK, fontsize=11, fontweight="bold")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    if ylim:
        ax.set_ylim(*ylim)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)


fig, axs = plt.subplots(2, 2, figsize=(11, 8), facecolor="white")

# 1. Main evaluation: per seed and overall
ax = axs[0, 0]
seeds = ev["per_seed"]
names = [p["run"].replace("seed_", "seed ") for p in seeds] + ["all 150"]
entries = []
for p in seeds:
    n, k = p["n"], p["k"]
    z = 1.959964
    ph = k / n
    d = 1 + z * z / n
    c = (ph + z * z / (2 * n)) / d
    h = z * math.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / d
    entries.append({"success": ph, "wilson95": [c - h, c + h]})
entries.append({"success": ev["success"], "wilson95": ev["wilson95"]})
xs = list(range(len(names)))
dots(ax, xs, entries, default_x=xs[-1])
ax.set_xticks(xs, names)
style(ax, f"Success rate: {pct(ev['success']):.1f}% overall", "Evaluation seed (50 episodes each)")

# 2. Success vs denoising steps
ax = axs[0, 1]
ks = sorted(sw["num_inference_steps"], key=int)
xs = [int(k) for k in ks]
dots(ax, xs, [sw["num_inference_steps"][k] for k in ks], default_x=100)
ax.set_xticks(xs, [f"{x}\n(trained)" if x == 100 else str(x) for x in xs])
style(ax, "Fewer denoising steps: 54-56% vs 64% (ranges overlap)", "Denoising steps per action chunk")

# 3. Latency vs denoising steps
ax = axs[1, 0]
lp = sorted(((r["num_inference_steps"], r["latency_ms_median"]) for r in lat), key=lambda t: t[0])
labels = [str(s) for s, _ in lp]
vals = [v for _, v in lp]
bars = ax.bar(labels, vals, width=0.55, color=[DEFAULT if s == 100 else BLUE for s, _ in lp])
for b, v in zip(bars, vals):
    ax.annotate(
        f"{v:.0f} ms",
        (b.get_x() + b.get_width() / 2, v),
        textcoords="offset points",
        xytext=(0, 4),
        ha="center",
        color=INK,
        fontsize=9,
    )
style(
    ax,
    "...but planning gets ~10x faster",
    "Denoising steps per action chunk",
    ylabel="Time to plan one chunk (ms, median)",
    ylim=(0, max(vals) * 1.15),
)

# 4. Success vs executed actions per chunk
ax = axs[1, 1]
ks = sorted(sw["n_action_steps"], key=int)
xs = [int(k) for k in ks]
dots(ax, xs, [sw["n_action_steps"][k] for k in ks], default_x=8)
ax.set_xticks(xs, [f"{x}\n(trained)" if x == 8 else str(x) for x in xs])
style(ax, "Actions per chunk: trained value 8 scored highest", "Actions carried out before re-planning")

fig.suptitle(
    "Diffusion Policy on PushT: results (dark = trained default; bars = 95% range)",
    x=0.01,
    ha="left",
    color=INK,
    fontsize=13,
)
fig.tight_layout(rect=(0, 0, 1, 0.96))
out = os.path.join(RES, "results_charts.png")
fig.savefig(out, dpi=150)
print(out)
