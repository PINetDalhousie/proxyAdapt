#!/usr/bin/env bash
# nvidia sweep: gpu variant + ttft/tpot for all three models at the current gpu clock.
# runs relative to this script so it works from any clone. no pmset here; the clock
# knob (if we get one) is set by the caller, see experiments/clock/sweep_clocks.sh.
set -euo pipefail
cd "$(dirname "$0")"

PY="${PY:-$HOME/__R_BIN/.venv/bin/python}"
test -x "$PY" || { echo "no python at $PY" >&2; exit 1; }
export PYTHONPATH="$PWD/shared:${PYTHONPATH:-}"
export HF_HOME="${HF_HOME:-$HOME/__R_BIN/hf-cache}"

CLK_TAG="${CLK_TAG:-auto}"
COOLDOWN="${COOLDOWN:-15}"

mkdir -p experiments/gpu_sweep/logs experiments/gpu_ttft_tpot/logs

for choice_tag in "1 qwen-0.5b" "2 qwen-1.5b" "3 llama-1b"; do
    set -- $choice_tag
    echo
    echo "=== gpu_sweep   model=$2 clk=$CLK_TAG ==="
    echo "$1" | "$PY" experiments/gpu_sweep/run.py 2>&1 \
        | tee "experiments/gpu_sweep/logs/${2}_pm-${CLK_TAG}.log" >/dev/null
    sleep "$COOLDOWN"
    echo "=== gpu_ttft_tpot   model=$2 clk=$CLK_TAG ==="
    echo "$1" | "$PY" experiments/gpu_ttft_tpot/run.py 2>&1 \
        | tee "experiments/gpu_ttft_tpot/logs/${2}_pm-${CLK_TAG}.log" >/dev/null
    sleep "$COOLDOWN"
done

echo
echo "done (clk=$CLK_TAG). gpu clocks now:"
nvidia-smi --query-gpu=clocks.sm,clocks.mem,power.draw --format=csv,noheader
