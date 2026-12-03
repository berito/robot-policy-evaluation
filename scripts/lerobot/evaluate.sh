#!/bin/bash
# Evaluate an experiment's policy with lerobot-eval: EVAL_EPISODES episodes for each seed in EVAL_SEEDS, at the
# trained setting and at every evaluation-only variant in EVAL_VARIANTS. Finished seeds are skipped (resumable).
#   bash scripts/lerobot/evaluate.sh CONFIG_FILE
# The same seed gives the same initial states in every setting, so settings can be compared episode by episode:
#   python -m robot_policy_eval.compare_evals RUN_NAME RUN_NAME/<variant> ...
# Output: outputs/eval/RUN_NAME/seed_*/ (trained setting), outputs/eval/RUN_NAME/<variant>/seed_*/,
#         results/RUN_NAME/eval_summary.json (trained setting).
source "$(dirname "$0")/_setup.sh" "$@"
POL="$(final_policy)"; policy_exists "$POL" || { echo "no trained policy (missing $RES/train_summary.json): run train.sh"; exit 1; }
COMMON=(--env.type=$ENV_TYPE --eval.n_episodes=$EVAL_EPISODES --eval.batch_size=$EVAL_BATCH --policy.device=cuda)
RC=0
bash "$PROJ/scripts/lib/eval_seeds.sh" "$RUN_NAME" "$POL" "$EVAL_SEEDS" -- "${COMMON[@]}" || RC=1
run "$PY" "${UTILS[@]}" aggregate --evals "$OUT_DIR/eval/$RUN_NAME/seed_*/eval_info.json" \
  --gpu "$OUT_DIR/eval/$RUN_NAME/seed_*/gpu_memory.csv" --label "$LABEL" --out "$RES/eval_summary.json" || RC=1
for V in "${EVAL_VARIANTS[@]}"; do
  read -r -a W <<< "$V"   # "<name> <lerobot-eval arguments...>"
  bash "$PROJ/scripts/lib/eval_seeds.sh" "$RUN_NAME/${W[0]}" "$POL" "$EVAL_SEEDS" -- "${COMMON[@]}" "${W[@]:1}" || RC=1
done
exit $RC
