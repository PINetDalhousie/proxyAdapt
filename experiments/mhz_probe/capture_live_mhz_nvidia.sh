#!/usr/bin/env bash
# watch the gpu sm/mem clock and power while a steady matmul runs. read-only, so it
# is safe on the shared card. this is the nvidia counterpart of the powermetrics
# capture used on apple, and shows how the clock boosts under load.
set -euo pipefail
cd "$(dirname "$0")"
PY="${PY:-$HOME/__R_BIN/.venv/bin/python}"
LOG=logs
mkdir -p "$LOG"

"$PY" - <<'PYLOAD' &
import time, torch
a = torch.randn(4096, 4096, device="cuda")
end = time.time() + 12
while time.time() < end:
    (a @ a)
    torch.cuda.synchronize()
PYLOAD
load=$!
sleep 1

nvidia-smi --query-gpu=timestamp,clocks.sm,clocks.mem,power.draw,utilization.gpu,temperature.gpu \
    --format=csv -lms 500 > "$LOG/mhz_nvidia.log" 2>&1 &
smi=$!

wait "$load"
sleep 1
kill "$smi" 2>/dev/null || true
echo "done. samples in $LOG/mhz_nvidia.log"
