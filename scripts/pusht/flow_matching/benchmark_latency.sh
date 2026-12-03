#!/bin/bash
# Chunk latency (GPU, batch 1) of the flow-matching head at every evaluated step count, plus DDIM for the baseline.
# The DDPM baseline's latencies are in results/diffusion_pusht/latency.json (same code, same GPU).
source "$(dirname "$0")/_setup.sh"
FM="$(final_policy)"; BASE="$(final_policy "$RESULTS_DIR/$BASELINE_RUN")"
RC=0
VARS=(); for N in $FM_STEPS; do VARS+=(--variant "num_inference_steps=$N"); done
[ -f "$RES/latency.json" ] || run "$PY" -m robot_policy_eval.latency --policy "$FM" --reps $LATENCY_REPS --out "$RES/latency.json" "${VARS[@]}" || RC=1
for N in $DDIM_STEPS; do
  O="$RES/latency_baseline_ddim_$N.json"
  [ -f "$O" ] || run "$PY" -m robot_policy_eval.latency --policy "$BASE" --reps $LATENCY_REPS --out "$O" \
    --variant "noise_scheduler_type=DDIM,num_inference_steps=$N" || RC=1
done
exit $RC
