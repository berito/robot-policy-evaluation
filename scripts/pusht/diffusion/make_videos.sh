#!/bin/bash
# Pick 2 successful and 2 failed rollouts from the rendered evaluation episodes (lerobot-eval renders
# the first 10 episodes of each seed), re-encode them as small H.264 MP4s, build a 2x2 montage,
# and check every file with ffprobe.
source "$(dirname "$0")/_setup.sh"
SEL="$RES/demo_selection.json"
run "$PY" "${UTILS[@]}" select-demo --evals "$OUT_DIR/eval/$RUN_NAME/seed_*" --out "$SEL" --n 2 || exit 1
exec bash "$PROJ/scripts/lib/encode_videos.sh" "$SEL" "$RES/videos" "pusht_diffusion" "$RES/demo_check.txt"
