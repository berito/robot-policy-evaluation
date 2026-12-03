#!/bin/bash
# Resumable, time-capped lerobot-train wrapper.
#   train_resumable.sh NAME CAP_SECONDS -- <lerobot-train arguments for a fresh run>
# - Run dir: $OUT_DIR/train/NAME (logs, GPU memory samples and time accounting in $OUT_DIR/train/NAME_logs). If it holds a checkpoint, training resumes from checkpoints/last with
#   --resume=true (model, optimizer, scheduler, RNG and data-sampler state come from the checkpoint).
# - Training wall time is accumulated across interruptions (heartbeat every 30 s); the run is stopped
#   when the cap is used up and the latest checkpoint is taken as final.
# - Keeps the last 2 numbered checkpoints (the final one is always the latest).
# - Writes $RESULTS_DIR/NAME/train_summary.json when finished.
# - Holds a lock so that two processes never train into the same run dir.
source "$(dirname "$0")/../../env.sh"; source "$PROJ/scripts/lib/common.sh"
NAME="$1"; CAP_S="$2"; shift 2; [ "$1" = "--" ] && shift
RUN="$OUT_DIR/train/$NAME"; META="$OUT_DIR/train/${NAME}_logs"
SEG="$META/time_segments"; LOGF="$META/train.log"; GPU="$META/gpu_memory.csv"
mkdir -p "$SEG" "$RESULTS_DIR/$NAME"
RESULT="$RESULTS_DIR/$NAME/train_summary.json"
exec 9> "$META/.lock"
flock -n 9 || { log "another process is training $NAME; refusing to start"; exit 75; }
if [ -f "$RESULT" ]; then log "$NAME already finished ($RESULT)"; exit 0; fi

used_s() { local t=0 f; for f in "$SEG"/*; do [ -f "$f" ] && t=$(( t + $(cat "$f") - $(basename "$f") )); done; echo $t; }

finalize() {  # $1 = reason
  local ck; ck="$(last_ckpt "$RUN")"
  if [ -z "$ck" ]; then log "no checkpoint to finalize"; return 1; fi
  prune_ckpts "$RUN" 2
  "$PY" - "$RUN" "$ck" "$(used_s)" "$(gpu_peak_mib "$GPU")" "$1" "$LOGF" "$RESULT" <<'EOF'
import json, sys, os
from robot_policy_eval import lerobot_runs as rp
run, ck, used, peak, reason, logf, out = sys.argv[1:]
cfg = json.load(open(os.path.join(ck, "pretrained_model", "train_config.json")))
rows = rp.parse_train_log(logf)
rp.write_json(out, {
    "run_dir": run, "final_checkpoint": ck, "final_step": int(os.path.basename(ck)),
    "planned_steps": cfg["steps"], "batch_size": cfg["batch_size"],
    "grad_accum": (cfg.get("accelerator") or {}).get("gradient_accumulation", {}).get("steps", 1)
        if isinstance((cfg.get("accelerator") or {}).get("gradient_accumulation"), dict) else 1,
    "train_wall_s": int(used), "peak_gpu_mib_nvidia_smi": int(peak),
    "peak_mem_gb_torch": max([r["mem_gb"] or 0 for r in rows] or [0]),
    "final_logged_loss": rows[-1]["loss"] if rows else None, "stop_reason": reason, "log": logf,
})
print(open(out).read())
EOF
}

USED=$(used_s); REMAIN=$(( CAP_S - USED ))
log "$NAME: training time used so far ${USED}s of cap ${CAP_S}s"
if [ "$REMAIN" -le 30 ]; then log "cap reached before start"; finalize "time_cap"; exit $?; fi

CK="$(last_ckpt "$RUN")"
if [ -n "$CK" ]; then
  log "resuming from $CK"
  CMD=(lerobot-train "--config_path=$CK/pretrained_model/train_config.json" --resume=true)
else
  if [ -d "$RUN" ]; then log "removing $RUN (no complete checkpoint in it)"; rm -rf "$RUN"; fi
  CMD=(lerobot-train "$@" "--output_dir=$RUN" "--job_name=$NAME")
fi

START=$(date +%s); echo "$START" > "$SEG/$START"
( while sleep 30; do date +%s > "$SEG/$START.tmp" && mv "$SEG/$START.tmp" "$SEG/$START"; done ) & HB=$!
gpu_monitor_start "$GPU"; prune_loop_start "$RUN" 2
trap 'kill $HB 2>/dev/null; gpu_monitor_stop; prune_loop_stop' EXIT
echo "===== segment start $(date '+%F %T'), remaining cap ${REMAIN}s =====" >> "$LOGF"
run timeout --signal=INT --kill-after=120 "$REMAIN" "${CMD[@]}" >> "$LOGF" 2>&1
RC=$?
date +%s > "$SEG/$START"; kill $HB 2>/dev/null
log "lerobot-train exit code $RC"
if [ $RC -eq 0 ]; then finalize "completed"; exit $?; fi
if [ $RC -eq 124 ] || [ $RC -eq 137 ] && [ "$(used_s)" -ge $(( CAP_S - 60 )) ]; then
  log "training time cap reached; latest checkpoint is final"; finalize "time_cap"; exit $?
fi
log "training failed (exit $RC); last 40 log lines:"; tr '\r' '\n' < "$LOGF" | tail -40
exit $RC
