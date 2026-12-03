#!/bin/bash
# Record the software environment, write the report (with the loss curve) and draw the charts.
#   bash scripts/pusht/diffusion/make_report.sh
# Output: results/diffusion_pusht/{environment.json, report.md, metrics.md, metrics.csv, charts}
source "$(dirname "$0")/_setup.sh"
run "$PY" -m robot_policy_eval.environment "$RES/environment.json" > /dev/null || exit 1
export SWEEP_SEED RUN_NAME
run "$PY" "$PROJ/scripts/pusht/diffusion/make_report.py"
run "$PY" "$PROJ/scripts/pusht/diffusion/make_charts.py"
