#!/usr/bin/env bash
# Apple Silicon sweeps. Writes to data/apple/<experiment>/<model>__pm-<mode>__n<N>.log
#
#   ./runners/apple.sh                    both experiments, current power mode
#   ./runners/apple.sh gpu_sweep          one experiment, current power mode
#   ./runners/apple.sh all low high auto  both experiments across the named modes
#
# Switching power mode needs sudo, taken from the credential file below. Without
# it, only the current mode can be measured.
set -uo pipefail
cd "$(dirname "$0")/.."

PY="${PY:-$HOME/Honors/Projects/zeus-energy/.venv/bin/python}"
CRED="${MAC_CRED:-$HOME/Honors/.pass.bin}"
export N_TRIALS="${N_TRIALS:-10}" WARMUP_TRIALS="${WARMUP_TRIALS:-1}"
test -x "$PY" || { echo "no python at $PY" >&2; exit 1; }

case "${1:-all}" in
    all) EXPS="gpu_sweep gpu_ttft_tpot";; *) EXPS="$1";;
esac
shift 2>/dev/null || true
MODES="${*:-current}"

mode_tag() { case "$(pmset -g | awk '/powermode/{print $2}')" in 0) echo auto;; 1) echo low;; 2) echo high;; *) echo unknown;; esac; }
ORIG=$(pmset -g | awk '/powermode/{print $2}')
restore() { [ "$MODES" != "current" ] && sudo -S pmset -a powermode "$ORIG" < "$CRED" 2>/dev/null; }
trap restore EXIT INT TERM

set_mode() {
    local want=$1
    case "$want" in auto) n=0;; low) n=1;; high) n=2;; esac
    sudo -S pmset -a powermode "$n" < "$CRED" 2>/dev/null
    sleep 3
    [ "$(mode_tag)" = "$want" ] || { echo "FAILED to set power mode $want"; return 1; }
    echo ">>> power mode $want"
}

run_one() {  # experiment, model-choice, model-tag, mode-tag
    local exp=$1 choice=$2 model=$3 tag=$4
    local dir="data/apple/$exp"
    mkdir -p "$dir"
    # a run at this n already exists -> skip rather than burn GPU time
    [ -f "$dir/${model}__pm-${tag}__n${N_TRIALS}.log" ] && { echo "  skip $model ($exp,$tag) already n=$N_TRIALS"; return; }
    local tmp; tmp=$(mktemp)
    if echo "$choice" | "$PY" "experiments/$exp/run.py" > "$tmp" 2>&1; then
        local n; n=$(awk '/variant: single/,/summary/' "$tmp" | grep -c 'measure)')
        mv "$tmp" "$dir/${model}__pm-${tag}__n${n}.log"
        echo "  ok $model ($exp,$tag) n=$n"
    else
        echo "  FAILED $model ($exp,$tag)"; tail -5 "$tmp"
    fi
    sleep "${COOLDOWN:-15}"
}

for mode in $MODES; do
    if [ "$mode" != "current" ]; then set_mode "$mode" || continue; fi
    tag=$(mode_tag)
    for exp in $EXPS; do
        for c in "1 qwen-0.5b" "2 qwen-1.5b" "3 llama-1b"; do
            set -- $c
            run_one "$exp" "$1" "$2" "$tag"
        done
    done
done
echo "done"
