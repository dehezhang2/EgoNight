#!/bin/bash
# Run feature-based retrieval for all four query/database illumination pairs
# (Day->Day, Night->Night, Day->Night, Night->Day).
#
# Usage: bash retrieval/scripts/run_retrieval.sh <spatial|temporal> <features_dir> <output_dir>
#
# Optional environment variables: CLIP_LEN (default 5), SHIFT_MIN (0), SHIFT_MAX (20).
set -euo pipefail

if [ "$#" -ne 3 ]; then
  echo "Usage: $0 <spatial|temporal> <features_dir> <output_dir>" >&2
  exit 1
fi

TASK=$1
FEATURES_DIR=$2
OUTPUT_DIR=$3
CLIP_LEN=${CLIP_LEN:-5}
SHIFT_MIN=${SHIFT_MIN:-0}
SHIFT_MAX=${SHIFT_MAX:-20}
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

case "$TASK" in
  spatial|temporal) ;;
  *)
    echo "Unknown task '$TASK' (expected spatial or temporal)" >&2
    exit 1
    ;;
esac

for PAIR in "Day Day" "Night Night" "Day Night" "Night Day"; do
  set -- $PAIR
  python "$HERE/${TASK}_retrieval.py" \
    --features_dir "$FEATURES_DIR" \
    --query_condition "$1" \
    --database_condition "$2" \
    --clip_len "$CLIP_LEN" \
    --frame_shift_range "$SHIFT_MIN" "$SHIFT_MAX" \
    --output_dir "$OUTPUT_DIR"
done
