#!/usr/bin/env bash
# put the power limit and the clocks back to default, safe to run more than once
CRED="${GPU4_CRED:-$HOME/.gpu4_clk.bin}"
def=$(nvidia-smi --query-gpu=power.default_limit --format=csv,noheader,nounits)

if [ -r "$CRED" ]; then
    sudo -S /usr/bin/nvidia-smi -pl "$def" < "$CRED" >/dev/null 2>&1 || true
else
    sudo /usr/bin/nvidia-smi -pl "$def" >/dev/null 2>&1 || true
fi
bash "$(dirname "$0")/../clock/reset_clock.sh"
echo "power limit back to $(nvidia-smi --query-gpu=power.limit --format=csv,noheader)"
