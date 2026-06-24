#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
PYTHON="$(cd ../.. && pwd)/.venv/bin/python"
mkdir -p logs
"$PYTHON" run.py 2>&1 | tee "logs/run_$(date +%Y%m%d_%H%M%S).log"
