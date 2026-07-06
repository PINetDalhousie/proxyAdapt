#!/usr/bin/env bash
# lock the gpu graphics clock to a fixed value. needs a passwordless sudoers line
# for nvidia-smi -lgc, otherwise this stalls on a password prompt.
set -euo pipefail
mhz="${1:?usage: set_clock.sh <sm_mhz>}"
sudo nvidia-smi -lgc "${mhz},${mhz}"
echo "locked sm clock to ${mhz} MHz"
