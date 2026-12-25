#!/bin/bash
# Extract per-frame features for every scene under a frames directory.
#
# Usage: bash retrieval/scripts/extract_features.sh <dinov2|pe> <frames_dir> <features_dir>
#
# <frames_dir>   <scene_id>/{Day,Night}/frame_XXXX.jpg
# <features_dir> output: <scene_id>/{Day,Night}/{features.npy,names.txt}
set -euo pipefail

if [ "$#" -ne 3 ]; then
  echo "Usage: $0 <dinov2|pe> <frames_dir> <features_dir>" >&2
  exit 1
fi

ENCODER=$1
FRAMES_DIR=$2
FEATURES_DIR=$3
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

case "$ENCODER" in
  dinov2)
    python "$HERE/dinov2_extraction.py" \
      --data_dir "$FRAMES_DIR" \
      --out_dir "$FEATURES_DIR" \
      --model facebook/dinov2-base \
      --batch_size 16 \
      --num_workers 8 \
      --fp16
    ;;
  pe)
    # Needs the perception_models package on PYTHONPATH (see retrieval/README.md).
    python "$HERE/perception_encoder_extraction.py" \
      --data_dir "$FRAMES_DIR" \
      --out_dir "$FEATURES_DIR" \
      --model_config PE-Core-L14-336 \
      --batch_size 16 \
      --num_workers 8 \
      --fp16
    ;;
  *)
    echo "Unknown encoder '$ENCODER' (expected dinov2 or pe)" >&2
    exit 1
    ;;
esac
