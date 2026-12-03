#!/bin/bash
# Latency per action chunk (GPU, batch 1), parameter count and peak inference memory of an experiment's policy, at
# the trained setting and at each variant in LATENCY_VARIANTS ("key=value,key=value" overrides of the policy config,
# separated by spaces).
#   bash scripts/lerobot/benchmark_latency.sh CONFIG_FILE
# Output: results/RUN_NAME/latency.json. Skipped if it exists.
source "$(dirname "$0")/_setup.sh" "$@"
OUT="$RES/latency.json"; [ -f "$OUT" ] && { log "done already: $OUT"; exit 0; }
POL="$(final_policy)"; policy_exists "$POL" || { echo "no trained policy: run train.sh"; exit 1; }
VARS=(); for V in $LATENCY_VARIANTS; do VARS+=(--variant "$V"); done
run "$PY" -m robot_policy_eval.latency --policy "$POL" --reps "${LATENCY_REPS:-50}" --out "$OUT" "${VARS[@]}"
