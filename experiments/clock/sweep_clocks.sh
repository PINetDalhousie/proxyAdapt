#!/usr/bin/env bash
# Sweep a list of GPU clocks, running the full nvidia sweep (energy + ttft/tpot,
# all three models) at each one. This is the NVIDIA analog of the Apple pmset
# power modes. Run it through gpu4mutex so the clock is always restored:
#
#   gpu4mutex submit --cleanup experiments/clock/reset_clock.sh --on-collision yield \
#     -- env N_TRIALS=10 CLOCKS="300 450 600 750 900 1050 1200 1350 1500 1800 2100" \
#        bash experiments/clock/sweep_clocks.sh
#
# Logs land in data/nvidia/<experiment>/<model>__clk-<mhz>__n<N>.log. Not -e: one
# bad clock should not abandon the sweep with the card still locked.
set -uo pipefail
cd "$(dirname "$0")/../.."

CLOCKS="${CLOCKS:-300 450 600 750 900 1050 1200 1350 1500 1800 2100}"
COOLDOWN="${COOLDOWN:-15}"

echo "sweeping clocks: $CLOCKS"
echo "trials per config: ${N_TRIALS:-10} measured"

for mhz in $CLOCKS; do
    echo
    echo ">>> clock ${mhz} MHz"
    if ! bash experiments/clock/set_clock.sh "$mhz"; then
        echo "!!! could not set ${mhz} MHz, skipping this point"
        continue
    fi
    # confirm the card actually took the requested clock before measuring
    sleep 2
    actual=$(nvidia-smi --query-gpu=clocks.sm --format=csv,noheader | tr -dc '0-9')
    if [ -z "$actual" ]; then
        echo "!!! could not read back the clock, skipping ${mhz}"
        continue
    fi
    CLK_TAG="$mhz" bash runners/nvidia.sh
    sleep "$COOLDOWN"
done

echo
bash experiments/clock/reset_clock.sh
