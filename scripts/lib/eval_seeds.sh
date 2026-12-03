#!/bin/bash
# Evaluate one policy with lerobot-eval over several seeds; a seed whose eval_info.json exists is skipped.
#   eval_seeds.sh EVAL_NAME POLICY_PATH "SEEDS" -- <extra lerobot-eval arguments>
# Output: $OUT_DIR/eval/EVAL_NAME/seed_<seed>/{eval_info.json, eval.log, gpu_memory.csv, out/videos/...}
source "$(dirname "$0")/../../env.sh"; source "$PROJ/scripts/lib/common.sh"
NAME="$1"; POL="$2"; SEEDS="$3"; shift 3; [ "$1" = "--" ] && shift
BASE="$OUT_DIR/eval/$NAME"; mkdir -p "$BASE"; FAIL=0
exec 9> "$BASE/.lock"; flock -n 9 || { log "another process is evaluating $NAME"; exit 75; }
for S in $SEEDS; do
  D="$BASE/seed_$S"
  if [ -f "$D/eval_info.json" ]; then log "$NAME seed $S done already"; continue; fi
  rm -rf "$D"; mkdir -p "$D"
  gpu_monitor_start "$D/gpu_memory.csv"
  ( cd "$D" && run lerobot-eval "--policy.path=$POL" "$@" --seed=$S --output_dir="$D/out" ) > "$D/eval.log" 2>&1
  RC=$?; gpu_monitor_stop
  if [ $RC -eq 0 ] && [ -f "$D/out/eval_info.json" ]; then
    cp "$D/out/eval_info.json" "$D/eval_info.json.tmp" && mv "$D/eval_info.json.tmp" "$D/eval_info.json"
    log "$NAME seed $S: $(grep -a 'Success rate' "$D/eval.log" | tail -1 | sed 's/.*Success rate/Success rate/') peak GPU $(gpu_peak_mib "$D/gpu_memory.csv") MiB"
  else
    log "$NAME seed $S FAILED (exit $RC); last 40 lines:"; tr '\r' '\n' < "$D/eval.log" | tail -40; FAIL=1
  fi
done
exit $FAIL
