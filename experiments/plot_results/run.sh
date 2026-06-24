#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
PYTHON="$(cd ../.. && pwd)/.venv/bin/python"
"$PYTHON" run.py
