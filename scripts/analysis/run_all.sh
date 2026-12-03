#!/bin/bash
# Download the data the analysis scripts need and run them all. Everything runs on the CPU.
#   bash scripts/analysis/run_all.sh [NAME ...]
# NAME: action_representations action_tokenization robot_data_formats model_internals (default: all).
# Outputs go to $RESULTS_DIR/<NAME>/. Needs the main environment (install_lerobot_env.sh); robot_data_formats
# also needs the RLDS reader environment (install_rlds_reader.sh). model_internals for diffusion_pusht needs the
# Diffusion Policy trained by scripts/lerobot/train.sh configs/pusht/diffusion.env.
source "$(dirname "$0")/../../env.sh"; source "$PROJ/scripts/lib/common.sh"
export CUDA_VISIBLE_DEVICES=""
A="$PROJ/scripts/analysis"
WHAT="${*:-action_representations action_tokenization robot_data_formats model_internals}"

# Local folder of a Hugging Face dataset or model, downloading only the files that match the patterns.
hf_dir() { "$PY" - "$@" <<'EOF'
import sys
from huggingface_hub import snapshot_download
repo, kind, *patterns = sys.argv[1:]
print(snapshot_download(repo, repo_type=kind, allow_patterns=patterns or None))
EOF
}

RC=0
for W in $WHAT; do
  OUT="$RESULTS_DIR/$W"
  case "$W" in
    action_representations)
      run "$PY" "$A/action_representations_two_paths.py" --out "$OUT" || RC=1 ;;
    action_tokenization)
      LE="$(hf_dir lerobot/libero dataset 'meta/*' 'data/*')" && FAST="$(hf_dir physical-intelligence/fast model)" || { RC=1; continue; }
      run "$PY" "$A/action_tokenization.py" --lerobot "$LE" --fast "$FAST" --out "$OUT" || RC=1 ;;
    robot_data_formats)
      LE="$(hf_dir lerobot/libero dataset 'meta/*' 'data/*')" || { RC=1; continue; }
      RL="$(hf_dir openvla/modified_libero_rlds dataset 'libero_spatial_no_noops/1.0.0/*.json' \
            'libero_spatial_no_noops/1.0.0/libero_spatial-train.tfrecord-00000-of-00016')" || { RC=1; continue; }
      run "$PROJ/.venv-rlds/bin/python" "$A/read_rlds_episodes.py" \
        --shard "$RL/libero_spatial_no_noops/1.0.0/libero_spatial-train.tfrecord-00000-of-00016" --out "$OUT" || { RC=1; continue; }
      run "$PY" "$A/compare_lerobot_and_rlds.py" --lerobot "$LE" --rlds_dir "$OUT" --out "$OUT" || RC=1 ;;
    model_internals)
      run "$PY" "$A/trace_forward_pass.py" --model smolvla --out "$OUT" || RC=1
      run "$PY" "$A/trace_forward_pass.py" --model pi05 --out "$OUT" || RC=1
      POL="$("$PY" -c "import json,os,sys;print(os.path.join(os.environ['PROJ'],json.load(open(sys.argv[1]))['final_checkpoint']))" \
             "$RESULTS_DIR/diffusion_pusht/train_summary.json" 2>/dev/null)/pretrained_model"
      if [ -d "$POL" ]; then run "$PY" "$A/trace_forward_pass.py" --model diffusion_pusht --checkpoint "$POL" --out "$OUT" || RC=1
      else log "skipping diffusion_pusht: no trained Diffusion Policy (scripts/lerobot/train.sh configs/pusht/diffusion.env)"; fi ;;
    *) log "unknown analysis $W"; RC=1 ;;
  esac
done
exit $RC
