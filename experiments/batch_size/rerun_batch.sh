#!/usr/bin/env bash
# Batch-size sweep on gpu4 at a locked 900 MHz, all three models.
# Writes data/nvidia/batch_size/<model>__batchsweep__n<N>.log
set -uo pipefail
cd "$(dirname "$0")/../.."
PY="${PY:-$HOME/__R_BIN/.venv/bin/python}"
export PYTHONPATH="$PWD/shared:${PYTHONPATH:-}"
export HF_HOME="${HF_HOME:-$HOME/__R_BIN/hf-cache}"
export N_TRIALS="${N_TRIALS:-10}" WARMUP_TRIALS="${WARMUP_TRIALS:-1}"
CLK="${CLK:-900}"
dir="data/nvidia/batch_size"; mkdir -p "$dir"
bash experiments/clock/set_clock.sh "$CLK"
for choice_tag in "1 qwen-0.5b" "2 qwen-1.5b" "3 llama-1b"; do
    set -- $choice_tag
    out="$dir/${2}__batchsweep__n${N_TRIALS}.log"
    if [ -s "$out" ]; then echo "skip $out (exists)"; continue; fi
    echo "=== batch_size model=$2 @${CLK}MHz ==="
    tmp="$out.tmp"
    if echo "$1" | "$PY" experiments/batch_size/run.py > "$tmp" 2>&1; then
        mv "$tmp" "$out"
    else
        echo "!!! $2 failed, see $tmp"
    fi
    sleep 15
done
bash experiments/clock/reset_clock.sh
