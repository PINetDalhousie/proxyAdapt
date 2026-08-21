#!/usr/bin/env bash
# lock the gpu graphics clock to a fixed value.
# gpu4's sudoers has a NOPASSWD line for nvidia-smi but a later `(root) ALL` entry
# overrides it (last match wins), so a password is still required. GPU4_CRED points
# at the file holding it; if that file is absent we fall back to plain sudo.
set -euo pipefail
mhz="${1:?usage: set_clock.sh <sm_mhz>}"
CRED="${GPU4_CRED:-$HOME/.gpu4_clk.bin}"

if [ -r "$CRED" ]; then
    sudo -S /usr/bin/nvidia-smi -lgc "${mhz},${mhz}" < "$CRED" >/dev/null
else
    sudo /usr/bin/nvidia-smi -lgc "${mhz},${mhz}" >/dev/null
fi

actual=$(nvidia-smi --query-gpu=clocks.sm --format=csv,noheader)
echo "requested ${mhz} MHz; card now reports ${actual}"
