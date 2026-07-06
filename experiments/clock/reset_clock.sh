#!/usr/bin/env bash
# undo set_clock and hand the gpu back to its default boost behaviour. safe to run
# more than once, so it works as the gpu4mutex --cleanup for a clock sweep.
sudo nvidia-smi -rgc || true
echo "gpu clock reset to default"
