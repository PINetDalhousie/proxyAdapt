#!/usr/bin/env bash
# Usage: ./run.sh [model_choice]  where model_choice is 1=Qwen-0.5B, 2=Qwen-1.5B, 3=Llama-1B.
# Default is 1.
set -euo pipefail
cd "$(dirname "$0")"
PYTHON="$(cd ../.. && pwd)/.venv/bin/python"
MODEL_CHOICE="${1:-1}"
case "$MODEL_CHOICE" in
    1) tag="qwen-0.5b" ;;
    2) tag="qwen-1.5b" ;;
    3) tag="llama-1b" ;;
    *) echo "invalid model choice: $MODEL_CHOICE" >&2; exit 1 ;;
esac
PM=$(pmset -g 2>/dev/null | awk '/powermode/{print $2}')
case "$PM" in
    0) pm_tag="auto" ;;
    1) pm_tag="low" ;;
    2) pm_tag="high" ;;
    *) pm_tag="$PM" ;;
esac
mkdir -p logs
echo "$MODEL_CHOICE" | "$PYTHON" run.py 2>&1 | tee "logs/${tag}_pm-${pm_tag}.log"
