#!/bin/bash
# OpenPI environment (third_party/openpi/.venv): serves the pi0.5 policy to the LIBERO client.
# Follows the OpenPI README ("uv sync"); large Git LFS files are not needed.
source "$(dirname "$0")/../../env.sh"; source "$PROJ/scripts/lib/common.sh"
cd "$PROJ/third_party/openpi" || { echo "missing third_party/openpi: run  git submodule update --init --recursive"; exit 1; }
GIT_LFS_SKIP_SMUDGE=1 run uv sync || exit 1
GIT_LFS_SKIP_SMUDGE=1 run uv pip install -e . || exit 1
log "OpenPI environment ready"
