# Source this file before running anything:  source env.sh
# It keeps Python installs, package caches, model weights and datasets inside the repository folder,
# and makes the shared code in src/ importable from every environment.
PROJ="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export PROJ

# Caches and downloads (all inside the repo, all git-ignored)
export UV_PYTHON_INSTALL_DIR="$PROJ/.uv/python"
export UV_CACHE_DIR="$PROJ/.uv/cache"
export HF_HOME="$PROJ/.hf"                       # Hugging Face models and datasets
export OPENPI_DATA_HOME="$PROJ/.cache/openpi"    # OpenPI checkpoints (e.g. pi05_libero)
export TORCH_HOME="$PROJ/.cache/torch"
export XDG_CACHE_HOME="$PROJ/.cache"
export LIBERO_CONFIG_PATH="$PROJ/.libero"        # LIBERO's config.yaml (written by scripts/setup/install_libero_client.sh)

# Headless rendering for the simulators
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl

export HF_HUB_DISABLE_TELEMETRY=1
export TOKENIZERS_PARALLELISM=false

# Main environment (LeRobot) and the shared Python code
export PATH="$HOME/.local/bin:$PROJ/.venv/bin:$PATH"
export PY="$PROJ/.venv/bin/python"
export PYTHONPATH="$PROJ/src${PYTHONPATH:+:$PYTHONPATH}"

# PROFILE=full is the reported run; PROFILE=quick runs a few steps of every stage to check the pipeline.
export PROFILE="${PROFILE:-full}"
# Where runs write. Override both for a quick check, so it never mixes with the reported results.
export OUT_DIR="${OUT_DIR:-$PROJ/outputs}"        # checkpoints, raw evaluation output, logs (git-ignored)
export RESULTS_DIR="${RESULTS_DIR:-$PROJ/results}" # small final results (tables, charts, short videos)
mkdir -p "$OUT_DIR" "$RESULTS_DIR" "$TORCH_HOME"
