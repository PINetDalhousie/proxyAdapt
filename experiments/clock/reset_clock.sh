#!/usr/bin/env bash
# undo set_clock and hand the gpu back to its default boost behaviour.
# safe to run repeatedly, so it works as the gpu4mutex --cleanup for a clock sweep.
CRED="${GPU4_CRED:-$HOME/.gpu4_clk.bin}"

if [ -r "$CRED" ]; then
    sudo -S /usr/bin/nvidia-smi -rgc < "$CRED" >/dev/null 2>&1 || true
else
    sudo /usr/bin/nvidia-smi -rgc >/dev/null 2>&1 || true
fi
echo "gpu clock reset to default (now $(nvidia-smi --query-gpu=clocks.sm --format=csv,noheader))"
