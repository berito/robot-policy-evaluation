"""Diffusion (DDPM) head vs. flow-matching head on PushT: success and latency at each step count.

Same data, encoder, U-Net, chunk sizes, training steps and seed; only the action head's training target
and sampler differ (packages/lerobot_policy_diffusion_fm). Every setting is evaluated on the same
3 seeds x 50 episodes, so episode i of seed s starts from the same state for every setting: the
heads are compared episode by episode with an exact McNemar test.

Hypothesis, decision rules fixed before the results were seen (2026-12-02):
  H-a (success): flow matching with 10 steps is not worse than DDPM with 100 steps.
       Agreed if flow@10 success >= DDPM@100, or the paired exact McNemar test gives p >= 0.05.
  H-b (latency): flow@10 is about 10x faster per chunk than DDPM@100.
       Agreed if median latency ratio DDPM@100 / flow@10 >= 8.
Outputs: results/diffusion_fm_pusht/{comparison.json, comparison.md, comparison_chart.png}
"""

import glob
import os

from robot_policy_eval import lerobot_runs as ru
from robot_policy_eval.stats import mcnemar_exact

# Settings come from configs/pusht/flow_matching.env (exported by compare_heads.sh).
EV, RES = os.path.join(os.environ["OUT_DIR"], "eval"), os.environ["RESULTS_DIR"]
FM_RUN, BASE_RUN = os.environ.get("RUN_NAME", "diffusion_fm_pusht"), os.environ.get("BASELINE_RUN", "diffusion_pusht")
FM_STEPS = [int(x) for x in os.environ.get("FM_STEPS", "1 2 5 10 25 100").split()]
DDPM_STEPS = [int(x) for x in os.environ.get("DDPM_STEPS", "10 25 50").split()]
DDIM_STEPS = [int(x) for x in os.environ.get("DDIM_STEPS", "10").split()]
dst = os.path.join(RES, FM_RUN)
SETTINGS = {  # name -> (head, sampler, steps, glob of seed dirs)
    **{f"flow@{n}": ("flow matching", "Euler", n, f"{EV}/{FM_RUN}/steps_{n}/seed_*") for n in FM_STEPS},
    **{
        f"ddpm@{n}": ("diffusion", "DDPM", n, f"{EV}/{BASE_RUN}_sweep/num_inference_steps_{n}/seed_*")
        for n in DDPM_STEPS
    },
    "ddpm@100": ("diffusion", "DDPM", 100, f"{EV}/{BASE_RUN}/seed_*"),  # the baseline's trained setting
    **{f"ddim@{n}": ("diffusion", "DDIM", n, f"{EV}/{BASE_RUN}_ddim/steps_{n}/seed_*") for n in DDIM_STEPS},
}


def episodes(pattern):
    out = {}
    for d in sorted(glob.glob(pattern)):
        f = os.path.join(d, "eval_info.json")
        if os.path.exists(f):
            for e in ru.load_eval(f)[1]:
                out[(os.path.basename(d), e["episode_ix"])] = bool(e["success"])
    return out


rows, eps = {}, {}
for name, (head, sampler, n, pat) in SETTINGS.items():
    e = episodes(pat)
    eps[name] = e
    if not e:
        continue
    k, N = sum(e.values()), len(e)
    lo, hi = ru.wilson(k, N)
    rows[name] = {
        "head": head,
        "sampler": sampler,
        "steps": n,
        "episodes": N,
        "successes": k,
        "success": k / N,
        "wilson95": [lo, hi],
        "seeds": sorted({s for s, _ in e}),
    }


def lat(path, match):
    if not os.path.exists(path):
        return None
    for r in ru.read_json(path)["results"]:
        if match(r):
            return r["latency_ms_median"]


for n in FM_STEPS:
    if f"flow@{n}" in rows:
        rows[f"flow@{n}"]["latency_ms"] = lat(f"{dst}/latency.json", lambda r, n=n: r["num_inference_steps"] == n)
for n in DDPM_STEPS + [100]:
    if f"ddpm@{n}" in rows:
        rows[f"ddpm@{n}"]["latency_ms"] = lat(
            f"{RES}/{BASE_RUN}/latency.json", lambda r, n=n: r["num_inference_steps"] == n
        )
for n in DDIM_STEPS:
    if f"ddim@{n}" in rows:
        rows[f"ddim@{n}"]["latency_ms"] = lat(
            f"{dst}/latency_baseline_ddim_{n}.json", lambda r: r["overrides"].get("noise_scheduler_type") == "DDIM"
        )

tests = {}
for a, b in [
    ("flow@10", "ddpm@100"),
    ("flow@10", "ddpm@10"),
    ("flow@10", "ddim@10"),
    ("flow@100", "ddpm@100"),
    ("flow@5", "ddpm@100"),
]:
    if a in rows and b in rows:
        x, y, pv = mcnemar_exact(eps[a], eps[b])
        tests[f"{a} vs {b}"] = {
            "only_first_succeeds": x,
            "only_second_succeeds": y,
            "p_exact_mcnemar": pv,
            "difference": rows[a]["success"] - rows[b]["success"],
        }
verdict = {}
if "flow@10 vs ddpm@100" in tests:
    t = tests["flow@10 vs ddpm@100"]
    verdict["H-a success"] = "agreed" if (t["difference"] >= 0 or t["p_exact_mcnemar"] >= 0.05) else "not agreed"
    l1, l2 = rows["ddpm@100"].get("latency_ms"), rows["flow@10"].get("latency_ms")
    if l1 and l2:
        verdict["H-b latency"] = ("agreed" if l1 / l2 >= 8 else "not agreed") + f" (ratio {l1 / l2:.1f}x)"
train = {
    k: ru.read_json(f"{RES}/{k}/train_summary.json")
    for k in [BASE_RUN, FM_RUN]
    if os.path.exists(f"{RES}/{k}/train_summary.json")
}
out = {
    "settings": rows,
    "paired_tests": tests,
    "verdict": verdict,
    "training": {
        k: {x: v[x] for x in ["final_step", "train_wall_s", "final_logged_loss", "batch_size"]}
        for k, v in train.items()
    },
}
ru.write_json(f"{dst}/comparison.json", out)

order = [k for k in [f"flow@{n}" for n in FM_STEPS] + [f"ddim@{n}" for n in DDIM_STEPS] if k in rows] + [
    k for k in [f"ddpm@{n}" for n in sorted(set(DDPM_STEPS + [100]))] if k in rows
]
steps_trained = sorted({v["final_step"] for v in train.values()})
seed_count = len({s for r in rows.values() for s in r["seeds"]})
md = [
    "# Diffusion head vs. flow-matching head, PushT",
    "",
    "Same encoder, U-Net, data, chunk sizes, %s training steps and seed; only the action head's training target"
    % " / ".join(f"{s:,}" for s in steps_trained),
    "and sampler differ. Each row: %d seeds × %s episodes, identical starting states across rows."
    % (seed_count, os.environ.get("EVAL_EPISODES", "50")),
    "",
    "| Head | Sampler | Steps | Success | 95% range | Latency per chunk (ms, GPU) |",
    "|---|---|---|---|---|---|",
]
for k in order:
    r = rows[k]
    lat = r.get("latency_ms")
    md.append(
        f"| {r['head']} | {r['sampler']} | {r['steps']} | {r['success']:.1%} ({r['successes']}/{r['episodes']}) | {r['wilson95'][0]:.0%} to {r['wilson95'][1]:.0%} | {'' if lat is None else f'{lat:.0f}'} |"
    )
md += [
    "",
    "Paired comparisons (exact McNemar, same episodes):",
    "",
    "| Comparison | Difference | Episodes only first wins | Only second wins | p |",
    "|---|---|---|---|---|",
]
md += [
    f"| {k} | {t['difference']:+.1%} | {t['only_first_succeeds']} | {t['only_second_succeeds']} | {t['p_exact_mcnemar']:.3f} |"
    for k, t in tests.items()
]
md += ["", "Hypothesis (rules fixed before the results): " + "; ".join(f"**{k}: {v}**" for k, v in verdict.items())]
if train:
    md += [
        "",
        "Training: "
        + "; ".join(
            f"{k}: {v['train_wall_s'] / 60:.0f} min, final loss {v['final_logged_loss']} (losses are different quantities: noise vs. velocity)"
            for k, v in train.items()
        ),
    ]
open(f"{dst}/comparison.md", "w").write("\n".join(md) + "\n")
print("\n".join(md))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

fig, ax = plt.subplots(1, 2, figsize=(11, 4))
for prefix, lab, c, mk in [
    ("flow@", "flow matching (Euler)", "#2a6fdb", "o"),
    ("ddpm@", "diffusion (DDPM)", "#e8743b", "s"),
    ("ddim@", "diffusion (DDIM)", "#8c8c8c", "^"),
]:
    ks = [k for k in order if k.startswith(prefix)]
    if not ks:
        continue
    xs = [rows[k]["steps"] for k in ks]
    ys = [rows[k]["success"] for k in ks]
    err = [[y - rows[k]["wilson95"][0] for k, y in zip(ks, ys)], [rows[k]["wilson95"][1] - y for k, y in zip(ks, ys)]]
    ax[0].errorbar(
        xs, ys, yerr=err, marker=mk, color=c, label=lab, capsize=3, lw=1.5, ls="-" if prefix != "ddim@" else "none"
    )
    lx = [(rows[k]["steps"], rows[k]["latency_ms"]) for k in ks if rows[k].get("latency_ms")]
    if lx:
        ax[1].plot(*zip(*lx), marker=mk, color=c, label=lab, lw=1.5, ls="-" if prefix != "ddim@" else "none")
for x, t, yl in [
    (ax[0], "Success rate (3 seeds × 50 episodes, 95% range)", "success"),
    (ax[1], "Time to predict one action chunk (GPU)", "ms"),
]:
    x.set_xscale("log")
    x.set_xlabel("sampling steps")
    x.set_ylabel(yl)
    x.set_title(t, fontsize=10)
    x.spines[["top", "right"]].set_visible(False)
ax[1].set_yscale("log")
ax[0].legend(frameon=False, fontsize=8)
ax[0].set_ylim(0, 1)
fig.suptitle("PushT: same policy, diffusion head vs. flow-matching head", fontsize=11)
fig.tight_layout()
fig.savefig(f"{dst}/comparison_chart.png", dpi=130)
