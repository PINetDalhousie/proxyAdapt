#!/usr/bin/env bash
# Sequential sweep: gpu + ttft + cpu across all models and macOS power modes.
# Runs relative to this script's directory, so it works from any clone.
set -euo pipefail

cd "$(dirname "$0")"

PY="$PWD/.venv/bin/python"
test -x "$PY" || { echo "no python at $PY -- create .venv here first" >&2; exit 1; }

if [[ "$(uname)" != "Darwin" ]]; then
    echo "macOS-only (uses pmset for power modes). port to nvidia-smi -pl on Linux." >&2
    exit 1
fi

pm_tag() {
    case "$(pmset -g | awk '/powermode/{print $2}')" in
        0) echo auto ;; 1) echo low ;; 2) echo high ;; *) echo unknown ;;
    esac
}

COOLDOWN=15

run_gpu() {
    local choice=$1 tag=$2 pm=$(pm_tag)
    echo
    echo "=== gpu_sweep   model=$tag pm=$pm ==="
    echo "$choice" | "$PY" experiments/gpu_sweep/run.py 2>&1 \
        | tee "experiments/gpu_sweep/logs/${tag}_pm-${pm}.log" > /dev/null
    sleep "$COOLDOWN"
}

run_ttft() {
    local choice=$1 tag=$2 pm=$(pm_tag)
    echo
    echo "=== gpu_ttft_tpot   model=$tag pm=$pm ==="
    echo "$choice" | "$PY" experiments/gpu_ttft_tpot/run.py 2>&1 \
        | tee "experiments/gpu_ttft_tpot/logs/${tag}_pm-${pm}.log" > /dev/null
    sleep "$COOLDOWN"
}

run_cpu() {
    local choice=$1 tag=$2
    echo
    echo "=== cpu_sweep   model=$tag ==="
    echo "$choice" | "$PY" experiments/cpu_sweep/run.py 2>&1 \
        | tee "experiments/cpu_sweep/logs/${tag}.log" > /dev/null
    sleep "$COOLDOWN"
}

echo ">>> Auto"
sudo pmset -a powermode 0
sleep 1
for choice_tag in "1 qwen-0.5b" "2 qwen-1.5b" "3 llama-1b"; do
    set -- $choice_tag
    run_gpu  "$1" "$2"
    run_ttft "$1" "$2"
done

echo
echo ">>> LPM"
sudo pmset -a powermode 1
sleep 1
for choice_tag in "1 qwen-0.5b" "2 qwen-1.5b" "3 llama-1b"; do
    set -- $choice_tag
    run_gpu  "$1" "$2"
    run_ttft "$1" "$2"
done

echo
echo ">>> HPM"
sudo pmset -a powermode 2
sleep 1
for choice_tag in "1 qwen-0.5b" "2 qwen-1.5b" "3 llama-1b"; do
    set -- $choice_tag
    run_gpu  "$1" "$2"
    run_ttft "$1" "$2"
done

echo
echo ">>> CPU sweep"
sudo pmset -a powermode 0
sleep 1
run_cpu 1 qwen-0.5b
run_cpu 2 qwen-1.5b
run_cpu 3 llama-1b

echo
echo ">>> render figures"
"$PY" experiments/plot_results/run.py

echo
echo "done. final pmset:"
pmset -g | grep powermode
