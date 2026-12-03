#!/bin/bash
# OpenVLA evaluation environment (third_party/openvla/.venv) with the authors' pinned versions:
# Python 3.10, torch 2.2.0, transformers 4.40.1, flash-attn 2.5.5; plus bitsandbytes (8/4-bit) and LIBERO.
# LIBERO comes from OpenPI's submodule (the same upstream repo), so both models use the same simulator code.
source "$(dirname "$0")/../../env.sh"; source "$PROJ/scripts/lib/common.sh"
cd "$PROJ/third_party/openvla" || { echo "missing third_party/openvla: run  git submodule update --init --recursive"; exit 1; }
[ -x .venv/bin/python ] || run uv venv -q --python 3.10 .venv || exit 1
export VIRTUAL_ENV="$PWD/.venv"
run uv pip install -e . || exit 1
run uv pip install -r experiments/robot/libero/libero_requirements.txt || exit 1
run uv pip install packaging ninja "bitsandbytes==0.43.1" || exit 1
# Prebuilt wheel from the flash-attn release (torch 2.2 / CUDA 12 / Python 3.10 / old C++ ABI), so no CUDA compiler
# is needed; building flash-attn from source needs nvcc >= 11.6 matching torch's CUDA 12.1.
run uv pip install "https://github.com/Dao-AILab/flash-attention/releases/download/v2.5.5/flash_attn-2.5.5+cu122torch2.2cxx11abiFALSE-cp310-cp310-linux_x86_64.whl" || exit 1
# OpenVLA leaves these unpinned; the newest versions need protobuf >= 5, but TensorFlow 2.15 needs protobuf < 5.
# On Python 3.10 tensorflow-metadata <= 1.16 needs protobuf < 4.21, so protobuf 3.20.3, and wandb 0.17.9 (newer wandb has no protobuf-3 code).
# accelerate >= 1.x calls .to() on 8-bit/4-bit models, which transformers 4.40 refuses: use a version from the same time (spring 2024).
run uv pip install "protobuf==3.20.3" "tensorflow-metadata==1.16.1" "wandb==0.17.9" "accelerate==0.30.1" || exit 1
# Same simulator versions as OpenPI's LIBERO client (examples/libero/requirements.txt); newer mujoco breaks robosuite 1.4.1.
run uv pip install "mujoco==3.2.3" "bddl==1.0.1" || exit 1
run uv pip install -e "$PROJ/third_party/openpi/third_party/libero" || exit 1
log "OpenVLA environment ready"
