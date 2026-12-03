"""Read episodes of an RLDS dataset (TFRecord shards) without TensorFlow.

RLDS stores one episode per record, as a tf.train.Example in which every per-step field is
flattened over time ("steps/action" holds T*7 floats, "steps/observation/image" holds T JPEG/PNG
byte strings, ...). This script decodes one shard with the small `tfrecord` package and writes:
  <out>/rlds_episode_summary.json  : field list, dtype, per-step shape, bytes, for the first episode
  <out>/rlds_actions.npz           : actions, states and instruction of every episode in the shard
Run with the separate environment: .venv-rlds/bin/python (has `tfrecord`, not LeRobot).
"""

import argparse
import json
import os

import numpy as np
from tfrecord.reader import tfrecord_loader

p = argparse.ArgumentParser()
p.add_argument("--shard", required=True)
p.add_argument("--out", required=True)
a = p.parse_args()
os.makedirs(a.out, exist_ok=True)

episodes, summary = [], None
for rec in tfrecord_loader(a.shard, None):
    T = len(rec["steps/is_first"])
    if summary is None:
        summary = {"steps_in_episode": int(T), "fields": {}}
        for k, v in sorted(rec.items()):
            if isinstance(v, list) or (isinstance(v, np.ndarray) and v.dtype == object):  # byte strings (images, text)
                v = list(v)
                per = v[0] if v else b""
                summary["fields"][k] = {
                    "kind": "bytes per step",
                    "count": len(v),
                    "bytes_first_item": len(per),
                    "starts_with": per[:4].hex() if per else "",
                    "text_first_item": per.decode(errors="replace")[:80]
                    if k.endswith(("instruction", "file_path"))
                    else None,
                }
            else:
                arr = np.asarray(v)
                summary["fields"][k] = {
                    "kind": "numbers",
                    "dtype": str(arr.dtype),
                    "total_values": int(arr.size),
                    "values_per_step": arr.size / T if k.startswith("steps/") else arr.size,
                }
    episodes.append(
        {
            "action": np.asarray(rec["steps/action"], np.float32).reshape(T, -1),
            "state": np.asarray(rec["steps/observation/state"], np.float32).reshape(T, -1),
            "instruction": rec["steps/language_instruction"][0].decode(),
        }
    )
summary["episodes_in_shard"] = len(episodes)
summary["shard_bytes"] = os.path.getsize(a.shard)
json.dump(summary, open(os.path.join(a.out, "rlds_episode_summary.json"), "w"), indent=1)
np.savez(
    os.path.join(a.out, "rlds_actions.npz"),
    **{f"ep{i}_action": e["action"] for i, e in enumerate(episodes)},
    **{f"ep{i}_state": e["state"] for i, e in enumerate(episodes)},
    instructions=np.array([e["instruction"] for e in episodes]),
)
print(json.dumps(summary, indent=1))
