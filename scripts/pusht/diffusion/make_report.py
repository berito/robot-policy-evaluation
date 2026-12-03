#!/usr/bin/env python
"""Write results/diffusion_pusht/report.md, the loss curve and the sweep summary from the run's result files.

Every number in the report is read from a file written by a logged command (lerobot-train logs,
lerobot-eval eval_info.json files, robot_policy_eval.latency output). Interpretive sentences are
selected by fixed rules from those numbers (see docs/pusht/diffusion_policy.md).
"""

import glob
import os
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from robot_policy_eval import lerobot_runs as ru  # noqa: E402
from robot_policy_eval.metrics_table import build as build_table  # noqa: E402

PROJ = os.environ["PROJ"]
OUT = os.environ["OUT_DIR"]
RES = os.environ["RESULTS_DIR"]
RUN = "diffusion_pusht"
R = os.path.join(RES, RUN)
REP = R  # the report sits next to its result files
SWEEP_SEED = os.environ.get("SWEEP_SEED", "1000")


def j(name):
    p = os.path.join(R, name)
    return ru.read_json(p) if os.path.exists(p) else None


def rel(p):
    return os.path.relpath(p, REP)


def short(p):
    return p.replace(PROJ + "/", "").replace(PROJ, ".")


def pct(x):
    return f"{100 * x:.1f}%"


def ci(e):
    return f"{100 * e['wilson95'][0]:.1f} to {100 * e['wilson95'][1]:.1f}%"


def overlap(a, b):
    return not (a["wilson95"][1] < b["wilson95"][0] or b["wilson95"][1] < a["wilson95"][0])


def commands(pattern_any, limit=3):
    p = os.path.join(OUT, "commands.log")
    if not os.path.exists(p):
        return []
    out = []
    for line in open(p):
        if all(s in line for s in pattern_any):
            cmd = line.split("] ", 1)[1].strip()
            cmd = re.sub(r"^timeout --signal=\S+ --kill-after=\S+ \S+ ", "", cmd)
            out.append(short(cmd))
    return out[:limit]


def loss_plot(train):
    rows = ru.parse_train_log(ru.repo_path(train["log"]))
    if not rows:
        return None
    fig, ax = plt.subplots(figsize=(7, 3.6), dpi=130)
    ax.plot([r["step"] for r in rows], [r["loss"] for r in rows], lw=1.4, color="#2f6db5")
    ax.set_yscale("log")
    ax.set_xlabel("optimizer step")
    ax.set_ylabel("training loss (MSE on noise, log scale)")
    ax.set_title(
        f"Diffusion Policy on PushT: training loss (mean over {rows[1]['step'] - rows[0]['step'] if len(rows) > 1 else '?'} steps)"
    )
    ax.grid(alpha=0.3, which="both")
    fig.tight_layout()
    path = os.path.join(R, "loss_curve.png")
    fig.savefig(path)
    plt.close(fig)
    return path, rows


def sweep_summary():
    base_dir = os.path.join(OUT, "eval", RUN, f"seed_{SWEEP_SEED}", "eval_info.json")
    sweeps = {"num_inference_steps": {}, "n_action_steps": {}}
    if os.path.exists(base_dir):
        b = ru.aggregate([base_dir])
        sweeps["num_inference_steps"][100] = b
        sweeps["n_action_steps"][8] = b
    for d in glob.glob(os.path.join(OUT, "eval", f"{RUN}_sweep", "*")):
        name = os.path.basename(d)
        f = glob.glob(os.path.join(d, "seed_*", "eval_info.json"))
        if not f:
            continue
        var, val = name.rsplit("_", 1)
        if var in sweeps:
            a = ru.aggregate(f)
            info = ru.read_json(f[0])
            a["eval_s"] = (info.get("overall") or {}).get("eval_s")
            sweeps[var][int(val)] = a
    if os.path.exists(base_dir):
        info = ru.read_json(base_dir)
        for var, dflt in (("num_inference_steps", 100), ("n_action_steps", 8)):
            sweeps[var][dflt]["eval_s"] = (info.get("overall") or {}).get("eval_s")
    ru.write_json(
        os.path.join(R, "sweep_summary.json"),
        {
            k: {str(v): {kk: vv for kk, vv in s.items() if kk != "per_task"} for v, s in d.items()}
            for k, d in sweeps.items()
        },
    )
    return sweeps


def dataset_info(repo, rev):
    try:
        from huggingface_hub import hf_hub_download

        p = hf_hub_download(
            repo, "meta/info.json", repo_type="dataset", revision=rev if rev and rev != "unknown" else None
        )
        return ru.read_json(p)
    except Exception:  # noqa: BLE001
        return {}


def main():
    env = (
        ru.read_json(os.path.join(R, "environment.json")) if os.path.exists(os.path.join(R, "environment.json")) else {}
    )
    speed, train, ev, lat = j("train_speed.json"), j("train_summary.json"), j("eval_summary.json"), j("latency.json")
    table = build_table(RES, R, policies=[os.environ.get("RUN_NAME", "diffusion_pusht")])
    L = []
    w = L.append
    w("# Diffusion Policy on PushT\n")
    if ev:
        w(
            f"**Result.** The final checkpoint succeeded in {ev['n_success']} of {ev['n_episodes']} PushT episodes "
            f"({pct(ev['success'])}, 95% Wilson interval {ci(ev)}) over {len(ev['per_seed'])} evaluation seeds"
            + (
                f", after {train['final_step']} training steps in {train['train_wall_s'] / 3600:.2f} h on one GPU."
                if train
                else "."
            )
        )
        w("")
    # ---- setup
    w("## 1. Setup\n")
    if env:
        p = env.get("packages", {})
        w(
            f"- Hardware: {env.get('gpu')}; {env.get('cpu_cores')} CPU cores; {env.get('ram_gb')} GB RAM; {env.get('os')}."
        )
        w(
            f"- Software: Python {env.get('python')}, torch {env.get('torch')} (CUDA {env.get('cuda_runtime')}), lerobot {p.get('lerobot')}, "
            f"diffusers {p.get('diffusers')}, gym-pusht {p.get('gym-pusht')}, gymnasium {p.get('gymnasium')}."
        )
    if speed:
        di = dataset_info(speed.get("dataset"), speed.get("dataset_sha"))
        w(
            f"- Dataset: `{speed.get('dataset')}` (Hub revision `{speed.get('dataset_sha')}`): {di.get('total_episodes', 'n/a')} episodes, "
            f"{di.get('total_frames', 'n/a')} frames at {di.get('fps', 'n/a')} Hz (from its meta/info.json); "
            "observation = 96x96 RGB image + 2-D agent position, action = 2-D target position."
        )
    w(
        "- Policy: Diffusion Policy as implemented in lerobot, with the architecture settings of the released `lerobot/diffusion_pusht` "
        "checkpoint: horizon 16, 8 executed actions, 2 observation steps, 84x84 random crop, ResNet18 with GroupNorm trained from scratch, "
        "1-D conditional U-Net (down dims 512/1024/2048), DDPM with 100 training timesteps, epsilon prediction. "
        "Optimizer and schedule are the lerobot preset (Adam, lr 1e-4, cosine with 500 warm-up steps). "
        f"Batch size {speed.get('batch_size') if speed else 'n/a'}, training seed 1000."
    )
    if speed:
        w(
            f"- Training length: a {speed['measured_steps'][1]}-step run measured {speed['steps_per_s']:.2f} optimizer steps/s "
            f"(steps {speed['measured_steps'][0]} to {speed['measured_steps'][1]}). With a {speed['cap_s'] / 3600:.0f} h training budget and "
            f"{int(speed['safety_factor'] * 100)}% of it planned for optimizer steps, the run was set to {speed['planned_steps']} steps, "
            f"with a checkpoint every {speed['save_freq']} steps (optimizer, scheduler and RNG state included)."
        )
    if train:
        w(
            f"- Training outcome: stopped at step {train['final_step']} of {train['planned_steps']} ({train['stop_reason']}); "
            f"training wall time {train['train_wall_s'] / 3600:.2f} h; peak GPU memory {train['peak_gpu_mib_nvidia_smi']} MiB "
            f"(nvidia-smi, includes the CUDA context and allocator cache), {train['peak_mem_gb_torch']:.2f} GB allocated by torch."
        )
    w(
        "- Evaluation: `lerobot-eval` in `gym-pusht` (episode limit 300 steps at 10 Hz). Success = the T block covers the target "
        "region above the environment's threshold at any step. "
        + (
            f"{ev['per_seed'][0]['n']} episodes per seed, seeds "
            + ", ".join(s["run"].replace("seed_", "") for s in ev["per_seed"])
            + f" (seed s fixes the initial states of episodes s to s+{ev['per_seed'][0]['n'] - 1}). "
            if ev
            else ""
        )
        + "Average max reward = mean over episodes of the "
        "highest per-step coverage reward (0 to 1)."
    )
    w("")
    w("### Reproducing\n")
    w(
        "```bash\nsource env.sh\nCFG=configs/pusht/diffusion.env\n"
        "bash scripts/lerobot/train.sh $CFG                  # resumable; rerun to continue after an interruption\n"
        "bash scripts/lerobot/evaluate.sh $CFG               # 3 seeds x 50 episodes\n"
        "bash scripts/lerobot/benchmark_latency.sh $CFG\n"
        "bash scripts/pusht/diffusion/sweep_inference.sh      # experiment of section 4\n"
        "bash scripts/pusht/diffusion/make_videos.sh\n"
        "bash scripts/pusht/diffusion/make_report.sh\n```\n"
    )
    w("The underlying lerobot commands, as logged (`outputs/commands.log`):\n")
    cmds = (
        commands(["lerobot-train", "/train/diffusion_pusht ", "--dataset"], 1)
        + commands(["lerobot-train", "--resume=true", "/train/diffusion_pusht/"], 1)
        + commands(["lerobot-eval", f"/eval/{RUN}/seed_"], 3)
        + commands(["lerobot-eval", f"{RUN}_sweep"], 6)
    )
    w("```bash\n" + ("\n".join(cmds) if cmds else "# (no logged commands found)") + "\n```\n")
    # ---- metrics
    w("## 2. Metrics\n")
    w(table)
    w(
        "Latency is the median over repeated calls of one action-chunk prediction at batch size 1 "
        "(`src/robot_policy_eval/latency.py`: model forward on the GPU, CUDA-synchronized, pre-processing excluded, synthetic "
        "observation of the right shape). GPU memory figures are nvidia-smi peaks of the whole GPU (one job at a time), "
        "including the CUDA context and the allocator cache; evaluation runs all episodes of a seed as parallel environments.\n"
    )
    if ev:
        w("| Seed | Episodes | Successes | Success | Avg max reward |\n|---|---|---|---|---|")
        for s in ev["per_seed"]:
            w(
                f"| {s['run'].replace('seed_', '')} | {s['n']} | {s['k']} | {pct(s['success'])} | {s['avg_max_reward']:.3f} |"
            )
        w("")
    # ---- loss curve
    w("## 3. Training curve\n")
    lp = loss_plot(train) if train else None
    if lp:
        path, rows = lp
        w(f"![training loss]({rel(path)})\n")
        k = max(1, len(rows) // 10)
        first, last = rows[0], rows[-1]
        tail = rows[-k:]
        w(
            f"Logged loss went from {first['loss']:.3f} at step {first['step']} to {last['loss']:.4f} at step {last['step']} "
            f"(mean of the last {len(tail)} logged values: {sum(r['loss'] for r in tail) / len(tail):.4f}). The loss is the "
            "noise-prediction MSE at random diffusion timesteps; it is a weak proxy for task success, which is why the policy is judged "
            "by rollouts.\n"
        )
    else:
        w("Not available (no training log).\n")
    # ---- experiment
    w("## 4. Experiment: denoising steps and executed actions per chunk\n")
    w(
        "The question, setup and hypotheses with their decision rules were fixed before the sweep was run; they are in "
        '`docs/pusht/diffusion_policy.md` (section "Inference sweep"). The outcomes below apply those rules to the numbers.\n'
    )
    sw = sweep_summary()
    latv = {}
    if lat:
        for r in lat["results"]:
            latv[r["num_inference_steps"]] = r
    w("### Results\n")
    w(
        "| Setting | Success (k/n) | 95% Wilson CI | Avg max reward | Latency per chunk, ms (median) | Eval wall time (all episodes) |"
    )
    w("|---|---|---|---|---|---|")
    for var, dflt in (("num_inference_steps", 100), ("n_action_steps", 8)):
        for v in sorted(sw[var]):
            e = sw[var][v]
            if var == "num_inference_steps":
                lt = latv.get(v)
                lts = f"{lt['latency_ms_median']:.1f}" if lt else "n/a"
            else:
                lt = latv.get(100)
                lts = (
                    f"{lt['latency_ms_median']:.1f} (same chunk; {lt['latency_ms_median'] / v:.1f} per executed action)"
                    if lt
                    else "n/a"
                )
            tag = " (default)" if v == dflt else ""
            mr = f"{e['avg_max_reward']:.3f}" if e.get("avg_max_reward") is not None else "n/a"
            es = f"{e['eval_s']:.0f} s" if e.get("eval_s") else "n/a"
            w(
                f"| {var} = {v}{tag} | {e['n_success']}/{e['n_episodes']} ({pct(e['success'])}) | {ci(e)} | {mr} | {lts} | {es} |"
            )
    w("")
    w("### Outcome of the stated hypotheses\n")
    verdicts = []
    # H1
    if len(latv) >= 3:
        per = {k: v["latency_ms_median"] / k for k, v in latv.items() if k}
        spread = (max(per.values()) - min(per.values())) / min(per.values())
        ok = spread < 0.25
        verdicts.append(("H1", ok))
        w(
            f"- **H1 {'agreed' if ok else 'did not agree'}.** Latency per denoising step ranged from {min(per.values()):.2f} to "
            f"{max(per.values()):.2f} ms ({100 * spread:.0f}% spread; rule: under 25%)."
        )
    else:
        w("- H1: not evaluated (latency results missing).")
    nis = sw["num_inference_steps"]
    if 100 in nis and 50 in nis and 10 in nis:
        d50 = (
            "no detectable change"
            if overlap(nis[50], nis[100])
            else ("a clear drop" if nis[50]["success"] < nis[100]["success"] else "a clear rise")
        )
        d10 = (
            "no detectable change"
            if overlap(nis[10], nis[100])
            else ("a clear drop" if nis[10]["success"] < nis[100]["success"] else "a clear rise")
        )
        ok = d50 == "no detectable change" and d10 == "a clear drop"
        verdicts.append(("H2", ok))
        extra = ""
        if 25 in nis:
            d25 = (
                "no detectable change"
                if overlap(nis[25], nis[100])
                else ("a clear drop" if nis[25]["success"] < nis[100]["success"] else "a clear rise")
            )
            extra = f" At 25 steps: {d25} ({pct(nis[25]['success'])})."
        w(
            f"- **H2 {'agreed' if ok else 'did not agree'}.** Against 100 steps ({pct(nis[100]['success'])}): 50 steps showed {d50} "
            f"({pct(nis[50]['success'])}), 10 steps showed {d10} ({pct(nis[10]['success'])}).{extra}"
        )
    else:
        w("- H2: not evaluated (sweep results missing).")
    nas = sw["n_action_steps"]
    if 8 in nas and 15 in nas and (1 in nas or 4 in nas):
        drops = [
            v for v in (1, 4) if v in nas and not overlap(nas[v], nas[8]) and nas[v]["success"] < nas[8]["success"]
        ]
        lower15 = nas[15]["success"] < nas[8]["success"]
        clear15 = lower15 and not overlap(nas[15], nas[8])
        ok = not drops and lower15
        verdicts.append(("H3", ok))
        parts = ", ".join(f"{v}: {pct(nas[v]['success'])}" for v in sorted(nas))
        w(
            f"- **H3 {'agreed' if ok else 'did not agree'}.** Success by executed actions per chunk: {parts}. "
            f"{'Clear drop vs 8 at ' + ', '.join(map(str, drops)) + '. ' if drops else 'No clear drop at 1 or 4 executed actions. '}"
            f"At 15 the point estimate was {'lower' if lower15 else 'not lower'} than at 8"
            f"{' and the intervals do not overlap' if clear15 else (' but the intervals overlap' if lower15 else '')}."
        )
    else:
        w("- H3: not evaluated (sweep results missing).")
    if 100 in latv:
        w(
            f"- H4 (computed from the code path, not tested): every setting of n_action_steps predicts the same 16-step chunk "
            f"({latv[100]['latency_ms_median']:.0f} ms at 100 denoising steps), so model time per 300-step episode is about "
            + ", ".join(f"{300 / v * latv[100]['latency_ms_median'] / 1000:.0f} s at {v}" for v in sorted(nas))
            + " executed actions."
        )
    w("")
    # ---- interpretation
    w("## 5. What the numbers show and do not show\n")
    if ev:
        w(
            f"- They show that this pipeline (lerobot 0.7.0, one 16 GB GPU, {train['train_wall_s'] / 3600:.1f} h of training) produces a "
            f"Diffusion Policy that solves PushT in {pct(ev['success'])} of {ev['n_episodes']} evaluated episodes, with the 95% interval "
            f"{ci(ev)}. Across the {len(ev['per_seed'])} evaluation seeds success ranged from {pct(ev['seed_min'])} to {pct(ev['seed_max'])} "
            f"(sd {100 * ev['seed_sd']:.1f} percentage points), which is the variation due to initial states only."
        )
    w(
        "- They do not show variation across training runs: one training seed was run, so the interval covers episode sampling, "
        "not training randomness."
    )
    w(
        "- They are not a reproduction of published PushT numbers: training is shorter than the reference recipes, the success "
        "criterion is the environment's threshold rule, and no comparison with the released `lerobot/diffusion_pusht` checkpoint "
        "was made."
    )
    n_sw = next((e["n_episodes"] for d in sw.values() for e in d.values()), "n/a")
    w(
        f"- With {n_sw} episodes per sweep setting, differences smaller than roughly 15 to 20 percentage points are inside the intervals; "
        '"no detectable change" means no difference at that resolution, not equality.'
    )
    w(
        "- Latency is model-only at batch size 1 on this GPU. It excludes the simulator and pre-processing and does not transfer "
        "to other hardware.\n"
    )
    # ---- pipeline
    w("## 6. Artifacts\n")
    w(f"- Final checkpoint: `{short(train['final_checkpoint']) if train else 'n/a'}/pretrained_model`")
    w(
        f"- Evaluation outputs: `{short(os.path.join(OUT, 'eval', RUN))}/seed_*/eval_info.json`; sweep: `{short(os.path.join(OUT, 'eval', RUN + '_sweep'))}/`"
    )
    w(
        f"- Result files: `{short(R)}/` (train_speed, train_summary, eval_summary, latency, sweep_summary, loss_curve.png); table: `{short(os.path.join(R, 'metrics.md'))}`"
    )
    demo = os.path.join(R, "videos")
    vids = sorted(glob.glob(os.path.join(demo, "pusht_diffusion_*.mp4")))
    if vids:
        w(
            "- Example videos (H.264 MP4, checked with ffprobe, see `"
            + short(os.path.join(R, "demo_check.txt"))
            + "`): "
            + ", ".join(f"[{os.path.basename(v)}]({rel(v)})" for v in vids)
        )
    w("")
    text = "\n".join(L)
    os.makedirs(REP, exist_ok=True)
    dst = os.path.join(REP, "report.md")
    with open(dst + ".tmp", "w") as f:
        f.write(text)
    os.replace(dst + ".tmp", dst)
    print(f"wrote {dst} ({len(text.split())} words); verdicts: {verdicts}")


if __name__ == "__main__":
    main()
