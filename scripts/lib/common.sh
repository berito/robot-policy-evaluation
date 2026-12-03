# Shared shell helpers. Source after env.sh.
set -o pipefail

log() { echo "[$(date '+%F %T')] $*"; }

# Write stdin to a file atomically (temp file in the same directory, then rename).
atomic_write() {
  local dst="$1" tmp
  tmp="$(mktemp "$(dirname "$dst")/.tmp.XXXXXX")"
  cat > "$tmp" && mv -f "$tmp" "$dst"
}

# Run a command, recording it verbatim in $OUT_DIR/commands.log first.
run() {
  local line
  line="[$(date '+%F %T')] $(printf '%q ' "$@")"
  echo "+ $line"
  echo "$line" >> "$OUT_DIR/commands.log"
  "$@"
}

# Sample GPU memory every 2 s into a CSV while a stage runs.
gpu_monitor_start() {
  local csv="$1"
  nvidia-smi --query-gpu=timestamp,memory.used --format=csv,noheader,nounits -l 2 >> "$csv" 2>/dev/null &
  GPU_MON_PID=$!
}
gpu_monitor_stop() { [ -n "${GPU_MON_PID:-}" ] && kill "$GPU_MON_PID" 2>/dev/null; wait "$GPU_MON_PID" 2>/dev/null; GPU_MON_PID=""; }
gpu_peak_mib() { awk -F', ' '$2+0>m{m=$2+0} END{print m+0}' "$1" 2>/dev/null; }

# Resolve the checkpoint the `last` link points at (empty if none).
last_ckpt() {
  local d="$1/checkpoints/last"
  [ -L "$d" ] && [ -f "$d/pretrained_model/train_config.json" ] && readlink -f "$d"
}

# Keep the newest $2 numbered checkpoints at or below `last`; never touch the one `last` points to.
prune_ckpts() {
  local run_dir="$1" keep="${2:-2}" last
  last="$(last_ckpt "$run_dir")" || return 0
  [ -z "$last" ] && return 0
  local last_name; last_name="$(basename "$last")"
  ls -1 "$run_dir/checkpoints" 2>/dev/null | grep -E '^[0-9]+$' | sort -n \
    | awk -v l="$last_name" '$1+0<=l+0' | head -n -"$keep" \
    | while read -r c; do
        [ "$run_dir/checkpoints/$c" = "$last" ] && continue
        rm -rf "${run_dir:?}/checkpoints/$c"
      done
}
prune_loop_start() { ( while sleep 60; do prune_ckpts "$1" "${2:-2}"; done ) & PRUNE_PID=$!; }
prune_loop_stop() { [ -n "${PRUNE_PID:-}" ] && kill "$PRUNE_PID" 2>/dev/null; wait "$PRUNE_PID" 2>/dev/null; PRUNE_PID=""; }

# Read a key from a flat JSON file.
jget() { "$PY" -c "import json,sys;print(json.load(open(sys.argv[1]))[sys.argv[2]])" "$1" "$2"; }
