#!/usr/bin/env python
"""Record hardware and software versions to a JSON file:  python -m robot_policy_eval.environment OUT.json"""

import argparse
import importlib.metadata as md
import json
import os
import platform
import subprocess

from robot_policy_eval.lerobot_runs import write_json


def sh(cmd):
    try:
        return subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=30).stdout.strip()
    except Exception as e:  # noqa: BLE001
        return f"error: {e}"


def ver(pkg):
    try:
        return md.version(pkg)
    except md.PackageNotFoundError:
        return None


def collect():
    """Hardware, OS, Python, PyTorch/CUDA and the versions of the main packages."""
    import torch

    env = {
        "gpu": sh("nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader"),
        "cpu_cores": os.cpu_count(),
        "ram_gb": round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30, 1),
        "os": sh("lsb_release -ds") or platform.platform(),
        "kernel": platform.release(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "packages": {
            p: ver(p)
            for p in [
                "lerobot",
                "torchvision",
                "diffusers",
                "transformers",
                "gym-pusht",
                "gymnasium",
                "mujoco",
                "robosuite",
                "hf-libero",
                "libero",
                "numpy",
                "av",
                "torchcodec",
            ]
        },
        "ffmpeg": sh("ffmpeg -version | head -1"),
    }
    return env


def main(argv=None):
    p = argparse.ArgumentParser(description="Record hardware and software versions to a JSON file.")
    p.add_argument("out", help="output JSON file")
    a = p.parse_args(argv)
    env = collect()
    write_json(a.out, env)
    print(json.dumps(env, indent=2))


if __name__ == "__main__":
    main()
