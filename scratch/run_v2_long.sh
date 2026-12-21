#!/usr/bin/env bash
# v2_long: per-session models 400 epochs, across-session models 100 epochs
# (same steps-per-model ratio as v1_long). Run from anywhere: bash scratch/run_v2_long.sh
# Trains, predicts and builds the Kaggle zip. Does NOT upload. One GPU job at a time.
set -euo pipefail

REPO="$HOME/repos/python/siclink-mouse-bci"
PKG="$REPO/data/raw/participant_package_en/participant_package_en/participant_package_en"
DATA="$REPO/data/raw/participant_package_en/siclink_chinese_character_decoding_dataset"
ADAPTER="$REPO/data/raw/participant_package_en/kaggle_submission_adapter/kaggle_submission_adapter"
RUN="$REPO/data/runs/v2_long"

if [ -e "$RUN" ]; then
  echo "$RUN already exists; pick a new name or remove it first." >&2
  exit 1
fi

cd "$PKG"
uv run --project "$REPO" python -m example.train --data "$DATA" --output "$RUN" --epochs 400 \
  --groups mice1/session1 mice1/session2 mice1/session3 mice1/session4 mice2/session1 mice2/session2 mice2/session3 mice2/session4 \
  2>&1 | tee "$REPO/data/runs/v2_long_per_session.log"
uv run --project "$REPO" python -m example.train --data "$DATA" --output "$RUN" --epochs 100 \
  --groups mice1/across_sessions mice2/across_sessions \
  2>&1 | tee "$REPO/data/runs/v2_long_across.log"
uv run --project "$REPO" python -m example.predict --data "$DATA" --checkpoints "$RUN" \
  --output "$REPO/data/submissions/v2_long" 2>&1 | tee "$REPO/data/runs/v2_long_predict.log"

cd "$REPO"
mkdir -p data/submissions/v2_long_kaggle
uv run python "$ADAPTER/convert_to_kaggle.py" data/submissions/v2_long.zip data/submissions/v2_long_kaggle/kaggle_submission.zip
echo "Done. Check the zip (one submission.csv, 30,200 unique IDs) before uploading."
