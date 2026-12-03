#!/bin/bash
# Download the LIBERO checkpoints of the models in configs/libero/models/ (their CHECKPOINT line).
#   bash scripts/setup/download_checkpoints.sh [--suite SUITE] [MODEL ...]
# MODEL: openvla, pi05, ... (default: every model). SUITE (default libero_spatial) picks the checkpoint for models
# that have one per suite (CHECKPOINT contains {suite}).
# Checkpoint sources:
#   hf:<repo id>      Hugging Face -> $HF_HOME
#   gcs:gs://<path>   public Google Cloud Storage folder -> $OPENPI_DATA_HOME, with download_gcs_checkpoint.py
#                     (timeouts, resume, checksum check; OpenPI's own downloader can hang on a stalled request).
#                     Needs the OpenPI environment (install_openpi.sh), which provides gcsfs.
source "$(dirname "$0")/../../env.sh"; source "$PROJ/scripts/lib/common.sh"
SUITE=libero_spatial
if [ "$1" = --suite ]; then SUITE="$2"; shift 2; fi
MODELS="$*"
[ -z "$MODELS" ] && MODELS="$(ls "$PROJ/configs/libero/models" | sed -n 's/\.env$//p')"

for M in $MODELS; do
  F="$PROJ/configs/libero/models/$M.env"
  [ -f "$F" ] || { echo "unknown model '$M' (no $F)"; exit 2; }
  CHECKPOINT=""; source "$F"
  [ -n "$CHECKPOINT" ] || { echo "$F has no CHECKPOINT line"; exit 2; }
  C="${CHECKPOINT//\{suite\}/${SUITE//_/-}}"
  log "$M: $C"
  case "$C" in
    hf:*)
      run "$PY" -c "import sys; from huggingface_hub import snapshot_download; print(snapshot_download(sys.argv[1]))" \
        "${C#hf:}" || exit 1 ;;
    gcs:*)
      run "$PROJ/third_party/openpi/.venv/bin/python" "$PROJ/scripts/setup/download_gcs_checkpoint.py" \
        "${C#gcs:}" "$OPENPI_DATA_HOME" || exit 1 ;;
    *) echo "unknown checkpoint source in $F: $C (use hf: or gcs:)"; exit 2 ;;
  esac
done
log "checkpoints ready"
