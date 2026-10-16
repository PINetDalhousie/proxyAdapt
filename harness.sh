#!/usr/bin/env bash
# Runs the harness on whatever machine this is.
#
#   ./harness.sh check
#   ./harness.sh idle
#   ./harness.sh run --model ~/models/qwen2.5-0.5b-instruct-q4_k_m.gguf --workload seq8
#
# On the Mac the energy counters need a root powermetrics next to them, so sudo
# asks for a password. Set MAC_CRED to a file holding it to skip the prompt.
set -euo pipefail
cd "$(dirname "$0")"
export PATH="$HOME/.local/bin:$PATH"

extra=""
case "$(uname -sm)" in
    "Darwin arm64")
        extra="--extra apple"
        if [ -f "${MAC_CRED:-}" ] && [ -z "${SUDO_ASKPASS:-}" ]; then
            export SUDO_ASKPASS="$PWD/runners/askpass.sh"
        fi
        ;;
    "Linux x86_64") extra="--extra nvidia" ;;
esac

if command -v uv > /dev/null; then
    exec uv run --quiet $extra proxyadapt "$@"
fi
# boards without uv: any python 3.12 or newer
exec "${PY:-$HOME/py312/bin/python3}" -m harness "$@"
