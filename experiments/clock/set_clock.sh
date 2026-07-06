#!/usr/bin/env bash
# lock the gpu graphics clock to a fixed value. needs the admin to have granted
# nvidia-smi clock permission (either -acp UNRESTRICTED or a sudoers line for -lgc).
set -euo pipefail
mhz="${1:?usage: set_clock.sh <sm_mhz>}"
nvidia-smi -lgc "${mhz},${mhz}"
echo "locked sm clock to ${mhz} MHz"
