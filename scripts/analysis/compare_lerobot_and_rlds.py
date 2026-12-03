"""Compare how the same LIBERO demonstrations are stored in LeRobot format and in RLDS format.

Inputs : the LeRobot dataset `lerobot/libero` (meta + parquet only, no videos) and the output of
         read_rlds_episodes.py (one RLDS shard of `openvla/modified_libero_rlds`, libero_spatial_no_noops).
Outputs: <out>/format_comparison.json and <out>/format_comparison.md
Also checks whether each RLDS episode appears in the LeRobot dataset (same actions, same length).
"""

import argparse
import glob
import json
import os

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

p = argparse.ArgumentParser()
p.add_argument("--lerobot", required=True)
p.add_argument("--rlds_dir", required=True)
p.add_argument("--out", required=True)
a = p.parse_args()

info = json.load(open(f"{a.lerobot}/meta/info.json"))
tasks = pd.read_parquet(f"{a.lerobot}/meta/tasks.parquet")
task_of = {int(r.task_index): t for t, r in tasks.iterrows()}
frames = pd.concat([pq.read_table(f).to_pandas() for f in sorted(glob.glob(f"{a.lerobot}/data/*/*.parquet"))])
frames = frames.sort_values("index")
act = np.stack(frames["action"].to_numpy()).astype(np.float32)
ep_idx = frames["episode_index"].to_numpy()
task_idx = frames["task_index"].to_numpy()
bounds = np.flatnonzero(np.diff(ep_idx)) + 1
starts = np.r_[0, bounds]
ends = np.r_[bounds, len(ep_idx)]
le_eps = {int(ep_idx[s]): (s, e) for s, e in zip(starts, ends)}
parquet_bytes = sum(os.path.getsize(f) for f in glob.glob(f"{a.lerobot}/data/*/*.parquet"))

rl = np.load(f"{a.rlds_dir}/rlds_actions.npz")
rl_sum = json.load(open(f"{a.rlds_dir}/rlds_episode_summary.json"))
n_rl = rl_sum["episodes_in_shard"]

# Match each RLDS episode to the LeRobot episode with the same length and closest actions.
by_len = {}
for e, (s, t) in le_eps.items():
    by_len.setdefault(t - s, []).append(e)
matches = []
for i in range(n_rl):
    ra = rl[f"ep{i}_action"]
    best = (None, np.inf)
    for e in by_len.get(len(ra), []):
        s, t = le_eps[e]
        d = float(np.abs(act[s:t] - ra).max())
        if d < best[1]:
            best = (e, d)
    instr = str(rl["instructions"][i])
    matches.append(
        {
            "rlds_episode": i,
            "steps": len(ra),
            "lerobot_episode": best[0],
            "max_abs_action_difference": None if best[0] is None else best[1],
            "same_instruction": None if best[0] is None else task_of[int(task_idx[le_eps[best[0]][0]])] == instr,
        }
    )
exact = [m for m in matches if m["max_abs_action_difference"] is not None and m["max_abs_action_difference"] < 1e-5]

# Storage per step.
rl_img = (
    rl_sum["fields"]["steps/observation/image"]["bytes_first_item"]
    + rl_sum["fields"]["steps/observation/wrist_image"]["bytes_first_item"]
)
out = {
    "lerobot": {
        "codebase_version": info["codebase_version"],
        "episodes": info["total_episodes"],
        "frames": info["total_frames"],
        "fps": info["fps"],
        "tasks": info["total_tasks"],
        "per_step_columns_in_parquet": [
            f.name + ": " + str(f.type)
            for f in pq.read_schema(sorted(glob.glob(f"{a.lerobot}/data/*/*.parquet"))[0])
            if not f.name.startswith("__")
        ],
        "images": {
            k: {"stored_as": "video", "codec": v["info"]["video.codec"], "shape": v["shape"]}
            for k, v in info["features"].items()
            if v["dtype"] == "video"
        },
        "parquet_bytes_per_step_without_images": parquet_bytes / info["total_frames"],
        "language": "once per task in meta/tasks.parquet; each frame stores task_index",
    },
    "rlds": {
        "episodes_in_shard": n_rl,
        "steps_first_episode": rl_sum["steps_in_episode"],
        "fields": rl_sum["fields"],
        "jpeg_bytes_per_step_both_cameras": rl_img,
        "shard_bytes_per_step": rl_sum["shard_bytes"] / sum(m["steps"] for m in matches),
        "language": "the instruction string is repeated in every step",
    },
    "same_demonstrations": {
        "rlds_episodes_checked": n_rl,
        "found_in_lerobot_with_identical_actions": len(exact),
        "found_with_same_instruction": sum(1 for m in exact if m["same_instruction"]),
        "matches": matches,
    },
}
os.makedirs(a.out, exist_ok=True)
json.dump(out, open(f"{a.out}/format_comparison.json", "w"), indent=1)

L, R = out["lerobot"], out["rlds"]
md = f"""# The same LIBERO demonstrations in LeRobot and RLDS format

Datasets: `lerobot/libero` (LeRobot {L["codebase_version"]}, all 4 LIBERO suites) and `openvla/modified_libero_rlds`
(`libero_spatial_no_noops`, the RLDS copy OpenVLA trains on; one shard of 16 read here).
Made by `scripts/analysis/compare_lerobot_and_rlds.py`.

| What one time step holds | LeRobot | RLDS |
|---|---|---|
| Action | `action`: 7 floats (column in a parquet table) | `steps/action`: 7 floats |
| Robot state | `observation.state`: 8 floats | `steps/observation/state`: 8 floats, plus `joint_state`: 7 floats |
| Camera images | not in the table: 2 AV1 videos per episode chunk, the frame is found by timestamp | 2 JPEG images stored inside the step ({R["jpeg_bytes_per_step_both_cameras"] / 1000:.0f} kB per step) |
| Language | `task_index` (an integer); the text is stored once in `meta/tasks.parquet` | the full instruction text, repeated in every step |
| Episode bookkeeping | `episode_index`, `frame_index`, `index`, `timestamp` | `is_first`, `is_last`, `is_terminal` |
| Reward / discount | not stored | `reward` (1 on the final step of a demo), `discount` |
| Normalisation statistics | precomputed in `meta/stats.json` | not stored; computed by the training code |

**Size.** LeRobot table without images: {L["parquet_bytes_per_step_without_images"]:.0f} bytes per step (images are in
separate video files). RLDS shard: {R["shard_bytes_per_step"] / 1000:.0f} kB per step, almost all of it JPEG images.

**Same demonstrations?** Of the {n_rl} RLDS episodes checked, {len(exact)} appear in the LeRobot dataset with
identical actions and length, {sum(1 for m in exact if m["same_instruction"])} of them with the same instruction text.
"""
open(f"{a.out}/format_comparison.md", "w").write(md)
print(md)
print([m for m in matches if m not in exact][:5])
