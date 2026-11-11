#!/usr/bin/env bash
# Every model in $MODEL_DIR through every workload, one log each.
# Writes to data/<machine>/llamacpp_<workload>/<model>__<knob>__n<N>.log
#
#   ./runners/sweep.sh orin-nano                  every workload
#   ./runners/sweep.sh apple-m4 single batch8     only these workloads
#   KNOB=pm-15w ./runners/sweep.sh orin-nano      name the power mode or clock in the filename
#   LLAMA_SERVER=/path/to/llama-server ...        when it is not on PATH or in ~/llama.cpp/build/bin
#
# The power mode or clock is set by the caller before this runs; KNOB only labels it.
set -uo pipefail
cd "$(dirname "$0")/.."

MACHINE="${1:?usage: sweep.sh <machine> [workload...]}"; shift
WORKLOADS="${*:-single seq8 batch8}"
MODEL_DIR="${MODEL_DIR:-$HOME/models}"
N_TRIALS="${N_TRIALS:-10}" WARMUP_TRIALS="${WARMUP_TRIALS:-1}"
KNOB="${KNOB:-default}"

# the orin has 8 GB shared with the gpu and llama-server's default 8 GB request cache fills it until the board freezes
if [ "$MACHINE" = orin-nano ]; then export LLAMA_ARG_CACHE_RAM="${LLAMA_ARG_CACHE_RAM:-2048}"; fi

for w in $WORKLOADS; do
    dir="data/$MACHINE/llamacpp_$w"; mkdir -p "$dir"
    for model in "$MODEL_DIR"/*.gguf; do
        tag=$(basename "$model" .gguf)
        ls "$dir/${tag}__${KNOB}__n"*.log > /dev/null 2>&1 && { echo "  skip $tag ($w)"; continue; }
        tmp=$(mktemp)
        if ./harness.sh --machine "$MACHINE" ${LLAMA_SERVER:+--server "$LLAMA_SERVER"} \
                run --model "$model" --workload "$w" \
                --trials "$N_TRIALS" --warmup "$WARMUP_TRIALS" > "$tmp" 2>&1; then
            n=$(grep -o -- "--- summary, n=[0-9]*" "$tmp" | grep -o "[0-9]*$")
            out="$dir/${tag}__${KNOB}__n${n}.log"
            mv "$tmp" "$out"
            echo "  ok $tag ($w)"; tail -9 "$out"
        else
            echo "  FAILED $tag ($w)"; tail -5 "$tmp"
        fi
        sleep "${COOLDOWN:-15}"
    done
done
