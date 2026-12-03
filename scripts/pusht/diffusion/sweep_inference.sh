#!/bin/bash
# Inference sweep, no retraining: vary the number of denoising steps (num_inference_steps) and,
# separately, the number of executed actions per chunk (n_action_steps). One variable at a time,
# the other held at the trained default. Denoising steps: every seed in EVAL_SEEDS; executed actions: SWEEP_SEED
# only. EVAL_EPISODES episodes per seed. The trained setting itself is scripts/lerobot/evaluate.sh's run (same
# seeds, same episodes).
# Output: outputs/eval/diffusion_pusht_sweep/{num_inference_steps,n_action_steps}_<value>/seed_*/
source "$(dirname "$0")/_setup.sh"
POL="$(final_policy)"; [ -d "$POL" ] || { echo "no trained policy"; exit 1; }
RC=0
for V in $SWEEP_INFERENCE_STEPS; do
  bash "$PROJ/scripts/lib/eval_seeds.sh" "${RUN_NAME}_sweep/num_inference_steps_$V" "$POL" "$EVAL_SEEDS" -- \
    --env.type=$ENV_TYPE --eval.n_episodes=$EVAL_EPISODES --eval.batch_size=$EVAL_BATCH --policy.device=cuda \
    --policy.num_inference_steps=$V || RC=1
done
for V in $SWEEP_ACTION_STEPS; do
  bash "$PROJ/scripts/lib/eval_seeds.sh" "${RUN_NAME}_sweep/n_action_steps_$V" "$POL" "$SWEEP_SEED" -- \
    --env.type=$ENV_TYPE --eval.n_episodes=$EVAL_EPISODES --eval.batch_size=$EVAL_BATCH --policy.device=cuda \
    --policy.n_action_steps=$V || RC=1
done
exit $RC
