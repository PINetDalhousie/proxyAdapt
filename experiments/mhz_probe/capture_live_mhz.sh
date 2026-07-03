#!/usr/bin/env bash
# Sweep the three macOS power modes and grab a powermetrics MHz snapshot of each
# while a steady matmul load is running on the GPU.
set -euo pipefail
cd "$(dirname "$0")"

PW=/tmp/sudopw
PY="$(cd ../.. && pwd)/.venv/bin/python"
LOG=logs

test -r "$PW" || { echo "no $PW"; exit 1; }
test -x "$PY" || { echo "no python at $PY"; exit 1; }
mkdir -p "$LOG"

capture() {
    local mode_num=$1 tag=$2
    echo
    echo "=== mode=$tag ==="
    sudo -S pmset -a powermode "$mode_num" < "$PW"
    sleep 2

    "$PY" load_driver.py 14 > "$LOG/load_${tag}.log" 2>&1 &
    local pid=$!
    sleep 3

    sudo -S powermetrics -i 500 -n 16 --samplers cpu_power,gpu_power \
        < "$PW" > "$LOG/mhz_${tag}.log" 2>&1

    wait "$pid" 2>/dev/null || true
    sleep 2
}

capture 0 auto
capture 1 lpm
capture 2 high

sudo -S pmset -a powermode 0 < "$PW"
echo
echo "done. logs in $LOG/"
