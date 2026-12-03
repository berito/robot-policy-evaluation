#!/bin/bash
# Train the policy of an experiment with lerobot-train: resumable (rerun the same command to continue) and capped
# at TRAIN_CAP_S seconds of training time.
#   bash scripts/lerobot/train.sh CONFIG_FILE
# Steps: TRAIN_STEPS and SAVE_FREQ from the settings file, or else the values measure_train_speed.sh sized to the
# time budget. Output: outputs/train/RUN_NAME/ (checkpoints, logs) and results/RUN_NAME/train_summary.json.
source "$(dirname "$0")/_setup.sh" "$@"
if [ -n "$POLICY_PATH" ]; then log "$CONFIG sets POLICY_PATH (a trained policy): nothing to train"; exit 0; fi
if [ -n "$TRAIN_STEPS" ]; then
  STEPS=$TRAIN_STEPS; SAVE=${SAVE_FREQ:-$(( TRAIN_STEPS / 10 ))}
  if [ "$PROFILE" = quick ]; then STEPS=$QUICK_STEPS; SAVE=$QUICK_SAVE_FREQ; fi
else
  SPEED="$RES/train_speed.json"
  [ -f "$SPEED" ] || { echo "$CONFIG sets no TRAIN_STEPS and $SPEED is missing: run measure_train_speed.sh first"; exit 1; }
  STEPS=$(jget "$SPEED" planned_steps); SAVE=$(jget "$SPEED" save_freq)
fi
log "$RUN_NAME: $STEPS steps, checkpoint every $SAVE steps, training time cap ${TRAIN_CAP_S}s"
exec bash "$PROJ/scripts/lib/train_resumable.sh" "$RUN_NAME" "$TRAIN_CAP_S" -- \
  --dataset.repo_id=$DATASET "${POLICY_ARGS[@]}" --env.type=$ENV_TYPE "${TRAIN_ARGS[@]}" \
  --steps=$STEPS --batch_size=$BATCH_SIZE --num_workers=$NUM_WORKERS --env_eval_freq=0 \
  --log_freq=$LOG_FREQ --save_freq=$SAVE --seed=$TRAIN_SEED
