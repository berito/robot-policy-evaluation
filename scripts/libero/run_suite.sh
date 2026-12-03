#!/bin/bash
# Run one model on a LIBERO suite, one task per process; a task whose task_result.json exists is skipped,
# so the run can be restarted after a crash or reboot and continues where it stopped.
#   run_suite.sh MODEL RUN_NAME TRIALS "TASK_IDS" [extra args for the model's evaluation script]
# MODEL names a settings file configs/libero/models/MODEL.env (openvla, pi05, ...), which says which environment and
# evaluation script to use and, if the model runs behind a policy server, how to start it.
# TASK_IDS e.g. "0 1 2 3 4 5 6 7 8 9". Output: $OUT_DIR/libero_eval/RUN_NAME/{task_XX/, gpu_memory.csv, run.log, summary.json}
# A policy server listens on $SERVER_PORT (default 8765); set SERVER_ARGS to change what it serves.
source "$(dirname "$0")/../../env.sh"; source "$PROJ/scripts/lib/common.sh"
if [ $# -lt 4 ]; then
  echo "usage: bash scripts/libero/run_suite.sh MODEL RUN_NAME TRIALS \"TASK_IDS\" [evaluation script arguments]"
  echo "  MODEL: $(ls "$PROJ/configs/libero/models" | sed -n 's/\.env$//p' | tr '\n' ' ')"
  echo "  e.g.   bash scripts/libero/run_suite.sh pi05 pi05_check 2 \"0\""
  exit 2
fi
MODEL="$1"; NAME="$2"; TRIALS="$3"; TASKS="$4"; shift 4
BASE="$OUT_DIR/libero_eval/$NAME"; mkdir -p "$BASE"
exec > >(tee -a "$BASE/run.log") 2>&1
exec 9> "$BASE/.lock"; flock -n 9 || { log "another process is running $NAME"; exit 75; }
log "start $MODEL $NAME trials=$TRIALS tasks=[$TASKS] extra=[$*]"

MODEL_FILE="$PROJ/configs/libero/models/$MODEL.env"
[ -f "$MODEL_FILE" ] || { log "unknown model $MODEL (no $MODEL_FILE)"; exit 2; }
EVAL_ENV=""; EVAL_SCRIPT=""; SERVER_DIR=""; SERVER_CMD=""; SERVER_ARGS_DEFAULT=""
source "$MODEL_FILE"
ENVFILE="$PROJ/$EVAL_ENV"; SCRIPT="$PROJ/$EVAL_SCRIPT"

SERVER_PID=""
cleanup() { gpu_monitor_stop; [ -n "$SERVER_PID" ] && kill "$SERVER_PID" 2>/dev/null && log "server stopped"; }
trap cleanup EXIT

export SERVER_PORT="${SERVER_PORT:-8765}"
export SERVER_ARGS="${SERVER_ARGS:-$SERVER_ARGS_DEFAULT}"
port_open() { (echo > /dev/tcp/127.0.0.1/$SERVER_PORT) 2>/dev/null; }

if [ -n "$SERVER_CMD" ]; then
  port_open && { log "port $SERVER_PORT is already in use; choose a free one with SERVER_PORT=<port>"; exit 1; }
  log "starting $MODEL policy server on port $SERVER_PORT: $SERVER_CMD (SERVER_ARGS=$SERVER_ARGS)"
  ( cd "$PROJ/$SERVER_DIR" && exec bash -c "exec $SERVER_CMD" ) > "$BASE/server.log" 2>&1 &
  SERVER_PID=$!
  for i in $(seq 1 180); do port_open && break; kill -0 $SERVER_PID 2>/dev/null || break; sleep 5; done
  port_open || { log "server did not come up; last lines:"; tail -n 30 "$BASE/server.log"; exit 1; }
  log "server ready"
  set -- --port "$SERVER_PORT" "$@"
fi

gpu_monitor_start "$BASE/gpu_memory.csv"
FAIL=0
for T in $TASKS; do
  D="$BASE/$(printf 'task_%02d' "$T")"
  if [ -f "$D/task_result.json" ]; then log "task $T done already"; continue; fi
  mkdir -p "$D"
  ( source "$ENVFILE" && run python "$SCRIPT" --task_id "$T" --trials "$TRIALS" --out_dir "$BASE" "$@" ) > "$D/eval.log" 2>&1
  RC=$?
  if [ $RC -eq 0 ] && [ -f "$D/task_result.json" ]; then
    log "task $T: $(grep -a '^TASK_RESULT' "$D/eval.log" | tail -n 1 | cut -c1-220)"
  else
    log "task $T FAILED (exit $RC); last 30 lines:"; tr '\r' '\n' < "$D/eval.log" | grep -v WARNING | tail -n 30; FAIL=1
  fi
done
gpu_monitor_stop
log "peak GPU memory (whole GPU) $(gpu_peak_mib "$BASE/gpu_memory.csv") MiB"
python3 -m robot_policy_eval.libero.summary "$BASE" && log "summary written"
log "end $NAME (fail=$FAIL)"
exit $FAIL
