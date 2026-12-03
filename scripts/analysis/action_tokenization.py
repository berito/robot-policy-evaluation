"""How many tokens does a chunk of robot actions cost, and how much is lost, with two tokenizers?

  binning  : OpenVLA / RT-2. Each action value -> one of 256 equal bins over [-1, 1]
             (after quantile normalisation). Tokens per chunk = steps x 7, always.
  FAST     : pi0-FAST. DCT over time per dimension, round (x scale), then BPE-compress the integers.
             "FAST universal" = the released tokenizer (physical-intelligence/fast);
             "FAST fitted"    = a BPE vocabulary fitted on LIBERO training episodes.

Data: all 1,693 LIBERO demonstrations (`lerobot/libero`, 7-D actions, 10 Hz). Episodes are split
80/20; FAST is fitted on the 80%, everything is measured on non-overlapping chunks of the 20%.
Outputs: <out>/metrics.json, <out>/tokens_and_error.png, <out>/example_reconstruction.png
"""

import argparse
import glob
import json
import os
import time

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from transformers import AutoProcessor

p = argparse.ArgumentParser()
p.add_argument("--lerobot", required=True)
p.add_argument("--fast", required=True)
p.add_argument("--out", required=True)
p.add_argument("--horizons", default="10,25,50")
p.add_argument("--scales", default="5,10,20")
a = p.parse_args()
os.makedirs(a.out, exist_ok=True)
rng = np.random.default_rng(0)

frames = pd.concat(
    [
        pq.read_table(f, columns=["action", "episode_index", "index"]).to_pandas()
        for f in sorted(glob.glob(f"{a.lerobot}/data/*/*.parquet"))
    ]
).sort_values("index")
act = np.stack(frames["action"].to_numpy()).astype(np.float64)
ep = frames["episode_index"].to_numpy()
eps = np.unique(ep)
rng.shuffle(eps)
n_tr = int(0.8 * len(eps))
train_eps, test_eps = set(eps[:n_tr].tolist()), set(eps[n_tr:].tolist())
# Quantile normalisation to [-1, 1] with 1st/99th percentiles of the training split (as OpenVLA and pi0-FAST do).
tr_mask = np.isin(ep, list(train_eps))
q01, q99 = np.quantile(act[tr_mask], 0.01, 0), np.quantile(act[tr_mask], 0.99, 0)


def norm(x):
    return np.clip(2 * (x - q01) / np.maximum(q99 - q01, 1e-8) - 1, -1, 1)


def unnorm(x):
    return (x + 1) / 2 * (q99 - q01) + q01


A = norm(act)
episodes = {e: A[ep == e] for e in eps}


def chunks(ids, H, stride):
    out = []
    for e in ids:
        x = episodes[e]
        for s in range(0, len(x) - H + 1, stride):
            out.append(x[s : s + H])
    return np.array(out)


def bin_tok(c, nb=256):
    t = np.clip(((c + 1) / 2 * nb).astype(int), 0, nb - 1)
    return t, (t + 0.5) / nb * 2 - 1


def fast_eval(tok, C):
    toks = tok(C)
    n = np.array([len(t) for t in toks])
    rec = tok.decode(toks, time_horizon=C.shape[1], action_dim=C.shape[2])
    return n, rec


universal = AutoProcessor.from_pretrained(a.fast, trust_remote_code=True)
res = {
    "setup": {
        "episodes_train": n_tr,
        "episodes_test": len(eps) - n_tr,
        "action_dim": 7,
        "fps": 10,
        "error_units": "mean absolute error in normalised units ([-1, 1] = 1st..99th percentile)",
        "position_error_units": "mean absolute error on the 3 position deltas, in raw action units",
    },
    "by_horizon": {},
    "fast_scale_sweep_H10": {},
}


def summarise(n, rec, C):
    err = np.abs(rec - C)
    raw = np.abs(unnorm(rec) - unnorm(C))[..., :3]
    return {
        "tokens_mean": float(np.mean(n)),
        "tokens_p95": float(np.percentile(n, 95)),
        "tokens_max": int(np.max(n)),
        "mae": float(err.mean()),
        "max_err_p99": float(np.percentile(err.max(axis=(1, 2)), 99)),
        "position_mae_raw": float(raw.mean()),
        "gripper_sign_errors": float(np.mean(np.sign(rec[..., 6]) != np.sign(C[..., 6]))),
    }


with np.errstate(all="ignore"):
    for H in [int(h) for h in a.horizons.split(",")]:
        Ctr, Cte = chunks(train_eps, H, max(1, H // 2)), chunks(test_eps, H, H)
        r = {"test_chunks": len(Cte)}
        t, rec = bin_tok(Cte)
        r["binning_256"] = summarise(np.full(len(Cte), H * 7), rec, Cte)
        n, rec = fast_eval(universal, Cte)
        r["fast_universal"] = summarise(n, rec, Cte)
        t0 = time.time()
        fitted = universal.fit(list(Ctr), scale=10, vocab_size=2048, time_horizon=H, action_dim=7)
        n, rec = fast_eval(fitted, Cte)
        r["fast_fitted"] = summarise(n, rec, Cte)
        r["fast_fitted"]["fit_seconds"] = time.time() - t0
        res["by_horizon"][H] = r
        if H == 10:
            example = (Cte, rec)
            for s in [float(x) for x in a.scales.split(",")]:
                f = universal.fit(list(Ctr), scale=s, vocab_size=2048, time_horizon=H, action_dim=7)
                n, rr = fast_eval(f, Cte)
                res["fast_scale_sweep_H10"][s] = summarise(n, rr, Cte)
        print(
            H,
            json.dumps(
                {
                    k: (v if not isinstance(v, dict) else {kk: round(vv, 4) for kk, vv in v.items()})
                    for k, v in r.items()
                }
            ),
        )
json.dump(res, open(f"{a.out}/metrics.json", "w"), indent=1)
print(json.dumps(res["fast_scale_sweep_H10"], indent=1))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

Hs = list(res["by_horizon"])
names = [
    ("binning_256", "256 bins (OpenVLA)", "#8c8c8c"),
    ("fast_universal", "FAST universal", "#7fa7e6"),
    ("fast_fitted", "FAST fitted on LIBERO", "#2a6fdb"),
]
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
w = 0.27
for i, (k, lab, c) in enumerate(names):
    ax[0].bar(
        np.arange(len(Hs)) + (i - 1) * w, [res["by_horizon"][H][k]["tokens_mean"] for H in Hs], w, label=lab, color=c
    )
    ax[1].bar(np.arange(len(Hs)) + (i - 1) * w, [res["by_horizon"][H][k]["mae"] for H in Hs], w, label=lab, color=c)
for x, t in zip(ax, ["Tokens per action chunk (mean)", "Reconstruction error (MAE, normalised)"]):
    x.set_xticks(range(len(Hs)))
    x.set_xticklabels([f"{H} steps\n({H / 10:.1f} s)" for H in Hs])
    x.set_title(t, fontsize=10)
    x.spines[["top", "right"]].set_visible(False)
ax[0].legend(frameon=False, fontsize=8)
fig.suptitle("LIBERO actions (7-D, 10 Hz), held-out episodes", fontsize=11)
fig.tight_layout()
fig.savefig(f"{a.out}/tokens_and_error.png", dpi=130)
C, rec = example
i = int(np.argmax(np.abs(C[:, :, :3]).sum((1, 2))))
fig, axs = plt.subplots(1, 4, figsize=(13, 3))
_, rb = bin_tok(C[i : i + 1])
for d, axd in enumerate(axs):
    dim = [0, 1, 2, 6][d]
    axd.plot(C[i, :, dim], "k-", lw=2, label="original")
    axd.plot(rb[0, :, dim], "s--", color="#8c8c8c", ms=3, label="256 bins")
    axd.plot(rec[i, :, dim], "o-", color="#2a6fdb", ms=3, label="FAST fitted")
    axd.set_title(["x", "y", "z", "gripper"][d] + " (normalised)", fontsize=9)
    axd.spines[["top", "right"]].set_visible(False)
axs[0].legend(frameon=False, fontsize=7)
fig.suptitle("One held-out 10-step chunk, decoded back to actions", fontsize=10)
fig.tight_layout()
fig.savefig(f"{a.out}/example_reconstruction.png", dpi=130)
