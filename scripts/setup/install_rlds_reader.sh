#!/bin/bash
# Small separate environment (.venv-rlds) for reading RLDS TFRecord files without TensorFlow.
# Only needed for scripts/analysis/read_rlds_episodes.py. Kept apart so that the main environment stays exactly
# as locked in uv.lock (this reader uses a newer numpy).
source "$(dirname "$0")/../../env.sh"; source "$PROJ/scripts/lib/common.sh"
cd "$PROJ" || exit 1
[ -x .venv-rlds/bin/python ] || run uv venv --python 3.12 .venv-rlds || exit 1
run uv pip install --python .venv-rlds "tfrecord==1.14.7" "protobuf==7.36.2" "crc32c==2.9.post0" "numpy==2.5.5"
