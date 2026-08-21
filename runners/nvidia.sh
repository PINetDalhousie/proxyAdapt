#!/usr/bin/env bash
# NVIDIA sweeps on gpu4. Writes to data/nvidia/<experiment>/<model>__clk-<mhz>__n<N>.log
#
# The clock is set by the caller (see experiments/clock/sweep_clocks.sh), which is
# how the frequency knob is swept. CLK_TAG names the clock in the output filename.
set -uo pipefail
cd "$(dirname "$0")/.."

PY="${PY:-$HOME/__R_BIN/.venv/bin/python}"
export PYTHONPATH="$PWD/shared:${PYTHONPATH:-}"
export HF_HOME="${HF_HOME:-$HOME/__R_BIN/hf-cache}"
export N_TRIALS="${N_TRIALS:-10}" WARMUP_TRIALS="${WARMUP_TRIALS:-1}"
test -x "$PY" || { echo "no python at $PY" >&2; exit 1; }

CLK_TAG="${CLK_TAG:-default}"

for exp in gpu_sweep gpu_ttft_tpot; do
    dir="data/nvidia/$exp"; mkdir -p "$dir"
    for c in "1 qwen-0.5b" "2 qwen-1.5b" "3 llama-1b"; do
        set -- $c
        [ -f "$dir/${2}__clk-${CLK_TAG}__n${N_TRIALS}.log" ] && { echo "  skip $2 ($exp,$CLK_TAG)"; continue; }
        tmp=$(mktemp)
        if echo "$1" | "$PY" "experiments/$exp/run.py" > "$tmp" 2>&1; then
            n=$(awk '/variant: single/,/summary/' "$tmp" | grep -c 'measure)')
            mv "$tmp" "$dir/${2}__clk-${CLK_TAG}__n${n}.log"
            echo "  ok $2 ($exp,$CLK_TAG) n=$n"
        else
            echo "  FAILED $2 ($exp,$CLK_TAG)"; tail -5 "$tmp"
        fi
        sleep "${COOLDOWN:-15}"
    done
done
echo "done (clk=$CLK_TAG)"
nvidia-smi --query-gpu=clocks.sm,power.draw --format=csv,noheader 2>/dev/null || true
