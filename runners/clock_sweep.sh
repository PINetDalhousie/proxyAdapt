#!/usr/bin/env bash
# Full ifeval at each gpu clock with llama.cpp. Submit through gpu4mutex with
# --cleanup experiments/clock/reset_clock.sh so the card never stays locked.
set -uo pipefail
cd "$(dirname "$0")/.."

CLOCKS="${CLOCKS:-1800 1350 900 600 300 2100 1500 1200 1050 750 450}"

for mhz in $CLOCKS; do
    bash experiments/clock/set_clock.sh "$mhz" || { echo "could not set $mhz, skipping"; continue; }
    sleep 2
    KNOB="clk-$mhz" bash runners/sweep.sh rtx8000 ifeval
done
bash experiments/clock/reset_clock.sh
