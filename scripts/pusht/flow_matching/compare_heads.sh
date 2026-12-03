#!/bin/bash
# Compare the two heads (success, paired tests, latency) and draw the chart.
#   bash scripts/pusht/flow_matching/compare_heads.sh
# Output: results/diffusion_fm_pusht/{comparison.json, comparison.md, comparison_chart.png}
source "$(dirname "$0")/_setup.sh"
export RUN_NAME BASELINE_RUN FM_STEPS DDPM_STEPS DDIM_STEPS EVAL_EPISODES
run "$PY" "$PROJ/scripts/pusht/flow_matching/compare_heads.py"
