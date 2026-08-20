#!/usr/bin/env bash
# Re-run the Apple GPU sweep at n=10 measured trials at the CURRENT power mode.
# No sudo: the power mode is left as-is, so this covers one mode only.
set -uo pipefail
cd "$(dirname "$0")"
PY="$HOME/Honors/Projects/zeus-energy/.venv/bin/python"
export N_TRIALS=10 WARMUP_TRIALS=1
pm=$(pmset -g | awk '/powermode/{print $2}')
case "$pm" in 0) tag=auto;; 1) tag=low;; 2) tag=high;; *) tag=unknown;; esac
echo "power mode: $tag  (n=$N_TRIALS measured + $WARMUP_TRIALS warmup)"
for c in "1 qwen-0.5b" "2 qwen-1.5b" "3 llama-1b"; do
  set -- $c
  echo "=== gpu_sweep $2 pm=$tag ==="
  out="experiments/gpu_sweep/logs/$2_pm-$tag.log"
  tmp=$(mktemp)
  if echo "$1" | "$PY" experiments/gpu_sweep/run.py > "$tmp" 2>&1; then
    mv "$tmp" "$out"; echo "  ok -> $out"; tail -2 "$out"
  else
    echo "  FAILED, keeping previous log. last lines:"; tail -5 "$tmp"
  fi
  sleep 15
done
echo "DONE $(date)"
