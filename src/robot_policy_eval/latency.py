#!/usr/bin/env python
"""Inference latency per action chunk, parameter count and peak inference memory of a LeRobot policy.

One timed call = policy.reset() followed by policy.select_action() on a preprocessed observation.
After reset the action queue is empty, so every call runs exactly one action-chunk prediction
(the same code path lerobot-eval uses). Batch size 1, CUDA synchronized before and after each call.
The observation is synthetic (random image pixels in [0, 1], random normal state, a fixed task
string for language-conditioned policies): it has the shapes and dtypes the policy expects.
Pre-processing (normalization, tokenization) is done once, outside the timed region.

Usage:
  python -m robot_policy_eval.latency --policy DIR_OR_REPO [--revision SHA] --out OUT.json [--reps N]
      [--variant name=value ...] [--task "..."]
Each --variant (e.g. num_inference_steps=10, or noise_scheduler_type=DDIM,num_inference_steps=10) is a separate measurement with those config fields changed.
"""

import argparse
import json
import statistics
import time
from contextlib import nullcontext

import torch
from lerobot.configs.policies import PreTrainedConfig
from lerobot.configs.types import FeatureType
from lerobot.policies.factory import get_policy_class, make_pre_post_processors
from lerobot.utils.import_utils import register_third_party_plugins

from robot_policy_eval.lerobot_runs import write_json


def parse_value(v):
    for cast in (int, float):
        try:
            return cast(v)
        except ValueError:
            pass
    return {"true": True, "false": False, "null": None}.get(v.lower(), v)


def measure(path, revision, overrides, reps, warmup, task):
    cfg = PreTrainedConfig.from_pretrained(path, revision=revision)
    for k, v in overrides.items():
        if not hasattr(cfg, k):
            raise AttributeError(f"{type(cfg).__name__} has no field {k}")
        setattr(cfg, k, v)
    cfg.device = "cuda"
    cfg.pretrained_path = path
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    policy = get_policy_class(cfg.type).from_pretrained(path, config=cfg, revision=revision)
    policy.to("cuda").eval()
    pre, _post = make_pre_post_processors(
        policy_cfg=cfg,
        pretrained_path=path,
        pretrained_revision=revision,
        preprocessor_overrides={
            "device_processor": {"device": "cuda"},
            "rename_observations_processor": {"rename_map": {}},
        },
    )
    g = torch.Generator().manual_seed(0)
    obs = {}
    for key, ft in cfg.input_features.items():
        if ft.type is FeatureType.VISUAL:
            obs[key] = torch.rand(*ft.shape, generator=g)
        else:
            obs[key] = torch.randn(*ft.shape, generator=g)
    obs["task"] = task
    batch = pre(obs)
    amp = torch.autocast(device_type="cuda") if getattr(cfg, "use_amp", False) else nullcontext()
    times = []
    with torch.inference_mode(), amp:
        for i in range(warmup + reps):
            policy.reset()
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            action = policy.select_action(dict(batch))
            torch.cuda.synchronize()
            if i >= warmup:
                times.append((time.perf_counter() - t0) * 1000)
    n_params = sum(p.numel() for p in policy.parameters())
    times.sort()
    res = {
        "overrides": overrides,
        "policy_type": cfg.type,
        "n_action_steps": getattr(cfg, "n_action_steps", None),
        "chunk_size": getattr(cfg, "chunk_size", getattr(cfg, "horizon", None)),
        "num_inference_steps": getattr(cfg, "num_inference_steps", None)
        or getattr(cfg, "num_steps", None)
        or getattr(getattr(policy, "diffusion", None), "num_inference_steps", None),
        "reps": reps,
        "warmup": warmup,
        "latency_ms_median": statistics.median(times),
        "latency_ms_p10": times[int(0.1 * (len(times) - 1))],
        "latency_ms_p90": times[int(0.9 * (len(times) - 1))],
        "latency_ms_mean": statistics.fmean(times),
        "action_shape": list(action.shape),
        "n_params": n_params,
        "peak_gpu_mem_mib_torch": torch.cuda.max_memory_allocated() / 2**20,
        "device": torch.cuda.get_device_name(0),
    }
    if res["n_action_steps"]:
        res["latency_ms_per_executed_action"] = res["latency_ms_median"] / res["n_action_steps"]
    del policy
    torch.cuda.empty_cache()
    return res


def main():
    register_third_party_plugins()  # so plugin policy types (e.g. diffusion_fm) are known
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", required=True)
    ap.add_argument("--revision", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--reps", type=int, default=50)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--task", default="pick up the black bowl and place it on the plate")
    ap.add_argument(
        "--variant",
        action="append",
        default=[],
        help="config override name=value[,name2=value2]; may repeat; each is measured separately",
    )
    a = ap.parse_args()
    runs = [{}] + [{kv.split("=")[0]: parse_value(kv.split("=", 1)[1]) for kv in v.split(",")} for v in a.variant]
    results = []
    for ov in runs:
        r = measure(a.policy, a.revision, ov, a.reps, a.warmup, a.task)
        print(json.dumps(r))
        results.append(r)
    write_json(a.out, {"policy": a.policy, "revision": a.revision, "results": results})


if __name__ == "__main__":
    main()
