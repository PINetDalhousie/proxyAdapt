#!/usr/bin/env bash
# cap the gpu board power in watts (rtx 8000 allows 100 to 260)
set -euo pipefail
watts="${1:?usage: set_power.sh <watts>}"
CRED="${GPU4_CRED:-$HOME/.gpu4_clk.bin}"

if [ -r "$CRED" ]; then
    sudo -S /usr/bin/nvidia-smi -pl "$watts" < "$CRED" >/dev/null
else
    sudo /usr/bin/nvidia-smi -pl "$watts" >/dev/null
fi
echo "requested ${watts} W; card limit now $(nvidia-smi --query-gpu=power.limit --format=csv,noheader)"
