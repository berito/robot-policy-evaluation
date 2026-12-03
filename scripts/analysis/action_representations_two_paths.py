"""Four ways to output actions, compared on a 2-D task with two valid answers.

Task. A point starts near (0, -1) and must reach (0, +1). A round obstacle sits at the origin.
Every demonstration goes around it, half on the left, half on the right (chosen at random, not
predictable from the start). A policy sees the start point and outputs a chunk of 16 2-D waypoints.

Models (same data, same MLP trunk size, same training steps):
  regression : MLP -> 32 numbers, MSE loss                       (like ACT / continuous regression)
  tokens     : each coordinate -> one of 64 bins; a small causal transformer predicts the 32 tokens
               one by one, sampled with temperature 1              (like OpenVLA / RT-2)
  diffusion  : DDPM, epsilon prediction, 100 train steps          (like Diffusion Policy)
  flow       : rectified flow, velocity prediction, Euler steps  (like pi0 / pi0.5)

Then diffusion and flow are sampled with 1, 2, 5, 20, 100 steps.
Outputs: <out>/{metrics.json, trajectories.png, sampling_steps.png}
"""

import argparse
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

p = argparse.ArgumentParser()
p.add_argument("--out", required=True)
p.add_argument("--steps", type=int, default=6000)
p.add_argument("--seed", type=int, default=0)
args = p.parse_args()
torch.manual_seed(args.seed)
np.random.seed(args.seed)
torch.set_num_threads(16)
H, D = 16, 2  # waypoints per chunk, coordinates
OBST_R = 0.35  # obstacle radius at the origin
N_TRAIN, N_TEST = 4000, 500


# ---------------- data ----------------
def demos(n, g):
    start = torch.stack(
        [torch.empty(n).uniform_(-0.15, 0.15, generator=g), -1 + torch.empty(n).uniform_(-0.05, 0.05, generator=g)], 1
    )
    side = torch.where(torch.rand(n, generator=g) < 0.5, -1.0, 1.0)  # -1 left, +1 right
    s = torch.linspace(0, 1, H + 1)[1:]  # progress along the path
    width = 0.6 + 0.1 * torch.rand(n, 1, generator=g)  # how wide the detour is
    x = start[:, :1] * (1 - s) + side[:, None] * width * torch.sin(math.pi * s)
    y = start[:, 1:] * (1 - s) + 1.0 * s
    traj = torch.stack([x, y], -1) + 0.01 * torch.randn(n, H, D, generator=g)
    return start, traj, side


g = torch.Generator().manual_seed(args.seed)
obs_tr, act_tr, _ = demos(N_TRAIN, g)
obs_te, _, _ = demos(N_TEST, torch.Generator().manual_seed(args.seed + 1))
LO, HI = -1.2, 1.2  # action range (used for normalising and binning)


def norm(a):
    return (a - LO) / (HI - LO) * 2 - 1


def unnorm(a):
    return (a + 1) / 2 * (HI - LO) + LO


A_tr = norm(act_tr).reshape(N_TRAIN, H * D)


def mlp(i, o, w=256):
    return nn.Sequential(
        nn.Linear(i, w), nn.SiLU(), nn.Linear(w, w), nn.SiLU(), nn.Linear(w, w), nn.SiLU(), nn.Linear(w, o)
    )


def temb(t, dim=32):  # sinusoidal time embedding, t in [0, 1]
    f = torch.exp(torch.arange(dim // 2) * -(math.log(1000) / (dim // 2 - 1)))
    a = t[:, None] * 100 * f[None]
    return torch.cat([a.sin(), a.cos()], 1)


def train(model, loss_fn, steps=args.steps, lr=1e-3, bs=256):
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    t0 = time.time()
    for _ in range(steps):
        idx = torch.randint(0, N_TRAIN, (bs,))
        loss = loss_fn(obs_tr[idx], A_tr[idx])
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
    return float(loss), time.time() - t0


# ---------------- 1. regression ----------------
reg = mlp(2, H * D)
reg_loss, reg_t = train(reg, lambda o, a: F.mse_loss(reg(o), a))


@torch.no_grad()
def sample_reg(o):
    return reg(o)


# ---------------- 2. tokens (autoregressive) ----------------
NB = 64  # bins per coordinate


def tokenize(a):
    return ((a + 1) / 2 * NB).long().clamp(0, NB - 1)


def detokenize(tok):
    return (tok.float() + 0.5) / NB * 2 - 1


class ARTok(nn.Module):
    def __init__(s, d=128, L=H * D):
        super().__init__()
        s.L = L
        s.tok = nn.Embedding(NB + 1, d)  # NB = start token
        s.pos = nn.Parameter(torch.randn(L, d) * 0.02)
        s.obs = nn.Linear(2, d)
        layer = nn.TransformerEncoderLayer(d, 4, 4 * d, dropout=0.0, batch_first=True, norm_first=True)
        s.tf = nn.TransformerEncoder(layer, 3)
        s.head = nn.Linear(d, NB)
        s.register_buffer("mask", nn.Transformer.generate_square_subsequent_mask(L))

    def forward(s, o, tok_in):  # tok_in: (B, L) = [start, t0, ..., t_{L-2}]
        x = s.tok(tok_in) + s.pos[: tok_in.shape[1]] + s.obs(o)[:, None]
        return s.head(s.tf(x, mask=s.mask[: tok_in.shape[1], : tok_in.shape[1]], is_causal=True))


ar = ARTok()


def ar_loss(o, a):
    t = tokenize(a)
    tin = torch.cat([torch.full_like(t[:, :1], NB), t[:, :-1]], 1)
    return F.cross_entropy(ar(o, tin).reshape(-1, NB), t.reshape(-1))


tok_loss, tok_t = train(ar, ar_loss, lr=5e-4)


@torch.no_grad()
def sample_tok(o, temp=1.0):
    seq = torch.full((o.shape[0], 1), NB, dtype=torch.long)
    for _ in range(H * D):
        logits = ar(o, seq)[:, -1] / temp
        nxt = torch.multinomial(F.softmax(logits, -1), 1)
        seq = torch.cat([seq, nxt], 1)
    return detokenize(seq[:, 1:])


# ---------------- 3. diffusion (DDPM) ----------------
T = 100
betas = torch.tensor(
    [
        min(
            1
            - (math.cos(((i + 1) / T + 0.008) / 1.008 * math.pi / 2) ** 2)
            / (math.cos((i / T + 0.008) / 1.008 * math.pi / 2) ** 2),
            0.999,
        )
        for i in range(T)
    ]
)
abar = torch.cumprod(1 - betas, 0)
dif = mlp(2 + 32 + H * D, H * D)


def dif_loss(o, a):
    t = torch.randint(0, T, (a.shape[0],))
    e = torch.randn_like(a)
    x = abar[t].sqrt()[:, None] * a + (1 - abar[t]).sqrt()[:, None] * e
    return F.mse_loss(dif(torch.cat([o, temb(t / T), x], 1)), e)


dif_loss_v, dif_t = train(dif, dif_loss)


@torch.no_grad()
def sample_dif(o, n_steps=100):
    """DDPM ancestral sampling on an evenly strided subset of the 100 training timesteps
    (what diffusers' DDPMScheduler does when num_inference_steps < num_train_timesteps)."""
    ts = list(range(T - 1, -1, -T // n_steps))[:n_steps] if n_steps < T else list(range(T - 1, -1, -1))
    x = torch.randn(o.shape[0], H * D)
    for k, t in enumerate(ts):
        tp = ts[k + 1] if k + 1 < len(ts) else -1
        ab, abp = abar[t], (abar[tp] if tp >= 0 else torch.tensor(1.0))
        e = dif(torch.cat([o, temb(torch.full((o.shape[0],), t / T)), x], 1))
        x0 = ((x - (1 - ab).sqrt() * e) / ab.sqrt()).clamp(-1, 1)
        beta_t = 1 - ab / abp
        mean = (abp.sqrt() * beta_t / (1 - ab)) * x0 + ((1 - beta_t).sqrt() * (1 - abp) / (1 - ab)) * x
        if tp >= 0:
            var = (1 - abp) / (1 - ab) * beta_t
            x = mean + var.clamp_min(1e-20).sqrt() * torch.randn_like(x)
        else:
            x = mean
    return x


# ---------------- 4. flow matching ----------------
flow = mlp(2 + 32 + H * D, H * D)


def flow_loss(o, a):
    t = torch.rand(a.shape[0])
    e = torch.randn_like(a)
    x = t[:, None] * e + (1 - t[:, None]) * a
    return F.mse_loss(flow(torch.cat([o, temb(t), x], 1)), e - a)


flow_loss_v, flow_t = train(flow, flow_loss)


@torch.no_grad()
def sample_flow(o, n_steps=10):
    x = torch.randn(o.shape[0], H * D)
    dt = 1.0 / n_steps
    for i in range(n_steps):
        t = torch.full((o.shape[0],), 1 - i * dt)
        x = x - dt * flow(torch.cat([o, temb(t), x], 1))
    return x.clamp(-1, 1)


# ---------------- evaluation ----------------
def metrics(a_norm):
    tr = unnorm(a_norm.reshape(-1, H, D))
    dist = tr.norm(dim=-1)  # distance of each waypoint to obstacle centre
    hit = (dist < OBST_R).any(1).float()
    mid_x = tr[:, H // 2 - 1, 0]
    left, right = (mid_x < -0.3).float(), (mid_x > 0.3).float()
    # Distance to the closest demonstration (mean over waypoints): how realistic each output is.
    act = act_tr[:1000].reshape(1000, -1)
    d = torch.cdist(tr.reshape(len(tr), -1), act) / math.sqrt(H)
    end_err = (tr[:, -1] - torch.tensor([0.0, 1.0])).norm(dim=-1)
    return {
        "collision_rate": hit.mean().item(),
        "left": left.mean().item(),
        "right": right.mean().item(),
        "middle": 1 - left.mean().item() - right.mean().item(),
        "dist_to_nearest_demo": d.min(1).values.mean().item(),
        "goal_error": end_err.mean().item(),
    }, tr


def timed(fn, *a, **k):
    torch.manual_seed(123)
    t0 = time.time()
    out = fn(*a, **k)
    return out, (time.time() - t0) / len(a[0]) * 1e3


res, trajs = {}, {}
for name, fn, kw in [
    ("regression", sample_reg, {}),
    ("tokens", sample_tok, {}),
    ("diffusion (100 steps)", sample_dif, {"n_steps": 100}),
    ("flow (10 steps)", sample_flow, {"n_steps": 10}),
]:
    out, ms = timed(fn, obs_te, **kw)
    m, tr = metrics(out)
    m["ms_per_sample_cpu_batched"] = ms
    res[name] = m
    trajs[name] = tr
res["_train"] = {
    "regression": [reg_loss, reg_t],
    "tokens": [tok_loss, tok_t],
    "diffusion": [dif_loss_v, dif_t],
    "flow": [flow_loss_v, flow_t],
    "note": "[final loss, train seconds]",
}
steps_res = {"diffusion": {}, "flow": {}}
steps_traj = {"diffusion": {}, "flow": {}}
for n in [1, 2, 5, 20, 100]:
    for name, fn in [("diffusion", sample_dif), ("flow", sample_flow)]:
        out, ms = timed(fn, obs_te, n_steps=n)
        m, tr = metrics(out)
        m["ms_per_sample_cpu_batched"] = ms
        steps_res[name][n] = m
        steps_traj[name][n] = tr
res["_steps"] = steps_res
res["_setup"] = {
    "train_demos": N_TRAIN,
    "test_starts": N_TEST,
    "train_steps": args.steps,
    "seed": args.seed,
    "obstacle_radius": OBST_R,
    "chunk": H,
    "bins": NB,
}
os.makedirs(args.out, exist_ok=True)
json.dump(res, open(os.path.join(args.out, "metrics.json"), "w"), indent=2)

# ---------------- plots ----------------
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def draw(ax, tr, title, n=60):
    ax.add_patch(plt.Circle((0, 0), OBST_R, color="#d9d9d9", zorder=0))
    for t in tr[:n]:
        ax.plot(t[:, 0], t[:, 1], lw=0.8, alpha=0.6, color="#2a6fdb")
    ax.plot(0, -1, "ko", ms=4)
    ax.plot(0, 1, "k*", ms=8)
    ax.set_xlim(-1.1, 1.1)
    ax.set_ylim(-1.15, 1.15)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(title, fontsize=9)


fig, axs = plt.subplots(1, 5, figsize=(16, 3.6))
draw(axs[0], act_tr, "Demonstrations")
for ax, (k, tr) in zip(axs[1:], trajs.items()):
    m = res[k]
    draw(ax, tr, f"{k}\ncollide {m['collision_rate']:.0%} · L {m['left']:.0%} / R {m['right']:.0%}")
fig.suptitle("Same data, four ways to output actions (grey = obstacle)", fontsize=11)
fig.tight_layout()
fig.savefig(os.path.join(args.out, "trajectories.png"), dpi=130)
fig, axs = plt.subplots(2, 5, figsize=(16, 7))
for r, name in enumerate(["diffusion", "flow"]):
    for c, n in enumerate([1, 2, 5, 20, 100]):
        m = steps_res[name][n]
        draw(
            axs[r, c],
            steps_traj[name][n],
            f"{name}, {n} step{'s' if n > 1 else ''}\ncollide {m['collision_rate']:.0%} · demo dist {m['dist_to_nearest_demo']:.2f}",
        )
fig.suptitle("Number of sampling steps (DDPM vs. flow matching, same network size)", fontsize=11)
fig.tight_layout()
fig.savefig(os.path.join(args.out, "sampling_steps.png"), dpi=130)
print(json.dumps({k: v for k, v in res.items() if not k.startswith("_")}, indent=1))
print(json.dumps(steps_res, indent=1))
