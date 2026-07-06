#!/usr/bin/env bash
# sweep a list of gpu clocks, running the whole nvidia sweep at each one. this is
# the energy-knob analog of the apple pmset power modes. run it through gpu4mutex:
#   gpu4mutex submit --cleanup experiments/clock/reset_clock.sh --on-collision yield \
#     -- bash experiments/clock/sweep_clocks.sh
# so the clock is always put back, even on cancel/stop/crash.
set -euo pipefail
cd "$(dirname "$0")/../.."

CLOCKS="${CLOCKS:-600 1200 1800}"   # sm mhz values; must be in nvidia-smi's supported list

i=0
for mhz in $CLOCKS; do
    case $i in 0) tag=low ;; 1) tag=auto ;; 2) tag=high ;; *) tag="clk${mhz}" ;; esac
    echo ">>> clock ${mhz} MHz (tag ${tag})"
    bash experiments/clock/set_clock.sh "$mhz"
    CLK_TAG="$tag" bash rerun_nvidia.sh
    i=$((i + 1))
done

bash experiments/clock/reset_clock.sh
