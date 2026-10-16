#!/usr/bin/env bash
# Sanity-check run on the Jetson Nano 2GB: speed only, the board has no power sensor.
# 64 prompt tokens in, 64 tokens out, 10 repetitions, GPU then CPU.
set -uo pipefail
cd ~/llama
OUT=~/llama/runs/2026-10-13; mkdir -p "$OUT"

{
    date -u +"start %Y-%m-%dT%H:%M:%SZ"
    head -1 /etc/nv_tegra_release
    sudo nvpmodel -q | head -1
    echo "gpu governor: $(cat /sys/devices/57000000.gpu/devfreq/57000000.gpu/governor)"
    free -m | sed -n 2,3p
    timeout 2 tegrastats --interval 1000 | head -1
} > "$OUT/board.txt" 2>&1

for m in qwen2.5-0.5b-instruct-q4_k_m qwen2.5-1.5b-instruct-q4_k_m; do
    for ngl in 99 0; do
        tag="${m}__ngl${ngl}__n10"
        ./bin/llama-bench -m "models/$m.gguf" -ngl "$ngl" -p 64 -n 64 -r 10 \
            -b 512 -ub 512 -t 4 -o jsonl > "$OUT/$tag.jsonl" 2> "$OUT/$tag.err"
        echo "$tag exit=$?" >> "$OUT/status.txt"
        timeout 2 tegrastats --interval 1000 | head -1 >> "$OUT/temps.txt"
        sleep 20
    done
done
date -u +"end %Y-%m-%dT%H:%M:%SZ" >> "$OUT/board.txt"
echo DONE >> "$OUT/status.txt"
