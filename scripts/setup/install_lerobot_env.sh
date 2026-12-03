#!/bin/bash
# Main environment (.venv, Python 3.12): LeRobot 0.7.0 with PushT, the flow-matching policy plugin, this repo's
# shared code and the development tools (pytest, ruff, pre-commit). Exact versions come from uv.lock.
#   bash scripts/setup/install_lerobot_env.sh
source "$(dirname "$0")/../../env.sh"; source "$PROJ/scripts/lib/common.sh"
cd "$PROJ" || exit 1
run uv sync --locked || exit 1
"$PY" -c "import lerobot, lerobot_policy_diffusion_fm, robot_policy_eval; print('LeRobot', lerobot.__version__, 'ready')"
