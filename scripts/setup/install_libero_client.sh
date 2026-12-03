#!/bin/bash
# LIBERO simulation environment (third_party/openpi/examples/libero/.venv, Python 3.8), as in OpenPI's
# examples/libero/README.md ("Without Docker"). Used by the pi0.5 client and by scripts/libero/random_action_rollout.py.
# Also writes LIBERO's config file to .libero/config.yaml, so LIBERO does not ask for paths on first use.
source "$(dirname "$0")/../../env.sh"; source "$PROJ/scripts/lib/common.sh"
OPENPI="$PROJ/third_party/openpi"; LIBERO="$OPENPI/third_party/libero"
[ -d "$LIBERO/libero" ] || { echo "missing $LIBERO: run  git submodule update --init --recursive"; exit 1; }
cd "$OPENPI" || exit 1
[ -x examples/libero/.venv/bin/python ] || run uv venv --python 3.8 examples/libero/.venv || exit 1
export VIRTUAL_ENV="$OPENPI/examples/libero/.venv"
run uv pip sync examples/libero/requirements.txt third_party/libero/requirements.txt \
  --extra-index-url https://download.pytorch.org/whl/cu113 --index-strategy=unsafe-best-match || exit 1
run uv pip install -e packages/openpi-client -e third_party/libero || exit 1

mkdir -p "$LIBERO_CONFIG_PATH"
B="$LIBERO/libero/libero"
cat > "$LIBERO_CONFIG_PATH/config.yaml" <<YAML
assets: $B/assets
bddl_files: $B/bddl_files
benchmark_root: $B
datasets: $LIBERO/libero/datasets
init_states: $B/init_files
YAML
log "LIBERO client environment ready; config in $LIBERO_CONFIG_PATH/config.yaml"
