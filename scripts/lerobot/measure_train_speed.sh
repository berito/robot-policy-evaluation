#!/bin/bash
# Measure training throughput on this GPU and size the training run to fit TRAIN_CAP_S.
#   bash scripts/lerobot/measure_train_speed.sh CONFIG_FILE
# Output: results/RUN_NAME/train_speed.json (planned_steps, save_freq), read by train.sh unless the settings file sets
# TRAIN_STEPS. Skipped if the file exists.
source "$(dirname "$0")/_setup.sh" "$@"
OUT="$RES/train_speed.json"
[ -f "$OUT" ] && { log "already measured: $OUT"; exit 0; }
RUN="$OUT_DIR/train/${RUN_NAME}_speed"; LOGF="$OUT_DIR/train/${RUN_NAME}_speed.log"
rm -rf "$RUN" "$LOGF"; mkdir -p "$OUT_DIR/train"
run lerobot-train --dataset.repo_id=$DATASET "${POLICY_ARGS[@]}" --env.type=$ENV_TYPE "${TRAIN_ARGS[@]}" \
  --steps=$SPEED_STEPS --batch_size=$BATCH_SIZE --num_workers=$NUM_WORKERS --env_eval_freq=0 \
  --log_freq=$(( LOG_FREQ < 50 ? LOG_FREQ : 50 )) --save_checkpoint=false --seed=$TRAIN_SEED \
  --output_dir="$RUN" --job_name=${RUN_NAME}_speed > "$LOGF" 2>&1 \
  || { tr '\r' '\n' < "$LOGF" | tail -40; exit 1; }
SHA=$("$PY" -c "from huggingface_hub import HfApi;print(HfApi().dataset_info('$DATASET').sha)" 2>/dev/null || echo unknown)
PARAMS=$(grep -ao "num_learnable_params=[0-9]*" "$LOGF" | head -1 | cut -d= -f2)
run "$PY" "${UTILS[@]}" speed --log "$LOGF" --out "$OUT.partial" --cap_s $TRAIN_CAP_S --safety $STEP_BUDGET_FRACTION \
  --skip $SPEED_SKIP --extra "{\"dataset\": \"$DATASET\", \"dataset_sha\": \"$SHA\", \"num_learnable_params\": ${PARAMS:-null}, \"batch_size\": $BATCH_SIZE}" || exit 1
if [ "$PROFILE" = quick ]; then
  "$PY" -c "import json,sys;d=json.load(open(sys.argv[1]));d.update(planned_steps=$QUICK_STEPS,save_freq=$QUICK_SAVE_FREQ);json.dump(d,open(sys.argv[1],'w'),indent=2)" "$OUT.partial"
fi
mv -f "$OUT.partial" "$OUT"; rm -rf "$RUN"; cat "$OUT"
