#!/bin/bash
# Evaluate the flow-matching head and the DDPM baseline at several step counts, same seeds and episodes.
# Every setting: seeds EVAL_SEEDS x EVAL_EPISODES episodes. Finished seeds are skipped (resumable).
#   flow matching : outputs/eval/diffusion_fm_pusht/steps_<N>/seed_*
#   DDPM baseline : outputs/eval/diffusion_pusht/seed_* (100 steps) and diffusion_pusht_sweep/num_inference_steps_<N>/seed_*
#   DDIM baseline : outputs/eval/diffusion_pusht_ddim/steps_<N>/seed_*
source "$(dirname "$0")/_setup.sh"
FM="$(final_policy)"; BASE="$(final_policy "$RESULTS_DIR/$BASELINE_RUN")"
[ -d "$FM" ] && [ -d "$BASE" ] || { echo "missing checkpoint(s): $FM $BASE"; exit 1; }
COMMON=(--env.type=$ENV_TYPE --eval.n_episodes=$EVAL_EPISODES --eval.batch_size=$EVAL_BATCH --policy.device=cuda)
RC=0
for N in $FM_STEPS; do
  bash "$PROJ/scripts/lib/eval_seeds.sh" "$RUN_NAME/steps_$N" "$FM" "$EVAL_SEEDS" -- "${COMMON[@]}" --policy.num_inference_steps=$N || RC=1
done
for N in $DDPM_STEPS; do
  bash "$PROJ/scripts/lib/eval_seeds.sh" "${BASELINE_RUN}_sweep/num_inference_steps_$N" "$BASE" "$EVAL_SEEDS" -- "${COMMON[@]}" --policy.num_inference_steps=$N || RC=1
done
for N in $DDIM_STEPS; do
  bash "$PROJ/scripts/lib/eval_seeds.sh" "${BASELINE_RUN}_ddim/steps_$N" "$BASE" "$EVAL_SEEDS" -- "${COMMON[@]}" \
    --policy.noise_scheduler_type=DDIM --policy.num_inference_steps=$N || RC=1
done
exit $RC
