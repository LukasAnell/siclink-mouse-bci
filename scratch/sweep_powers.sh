#!/usr/bin/env bash
# Sweep the reliability powers with the shifted features (-1 0 1). Run from the repo root
# with REPO, DATA and PKG defined (docs/baseline.md, Local layout). ~1 min per run.
# The first run (0.5 / 0.75) must reproduce the shift3 baseline in scratch/validate_shift3.json.
set -eu
cd "$REPO"
for ps in 0.25 0.5 1.0; do
  for p2 in 0.5 0.75 1.0; do
    uv run python scripts/identify.py validate --data "$DATA" --package "$PKG" \
      --shifts -1 0 1 --power-session "$ps" --power-t2 "$p2" \
      --out "scratch/validate_pow_${ps}_${p2}.json" 2>&1 | tail -n 8 > "scratch/validate_pow_${ps}_${p2}.log"
    echo "done session=$ps t2=$p2"
  done
done
