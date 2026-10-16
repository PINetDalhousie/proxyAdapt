#!/usr/bin/env bash
# One-time setup on a Jetson Orin Nano running JetPack 6.2.1.
# Builds llama.cpp with CUDA and downloads the models. See docs/jetson-orin-nano.md.
set -euo pipefail

LLAMA_TAG="${LLAMA_TAG:-v0.6.0}"
LLAMA_DIR="${LLAMA_DIR:-$HOME/llama.cpp}"
MODEL_DIR="${MODEL_DIR:-$HOME/models}"
HF=https://huggingface.co

# the desktop's update checker can hold the apt lock for a while after boot
APT="sudo apt-get -o DPkg::Lock::Timeout=600"
$APT update
$APT install -y build-essential cmake git wget curl libcurl4-openssl-dev
export PATH="$HOME/.local/bin:/usr/local/cuda/bin:$PATH"
command -v uv > /dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
if [ ! -x /usr/local/cuda/bin/nvcc ]; then
    $APT install -y nvidia-jetpack
fi
nvcc --version | tail -1

if [ ! -d "$LLAMA_DIR/.git" ]; then
    git clone --depth 1 --branch "$LLAMA_TAG" https://github.com/ggml-org/llama.cpp "$LLAMA_DIR"
fi
cmake -S "$LLAMA_DIR" -B "$LLAMA_DIR/build" -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON
cmake --build "$LLAMA_DIR/build" -j"${JOBS:-$(nproc)}" --target llama-server llama-cli llama-bench

mkdir -p "$MODEL_DIR"
cd "$MODEL_DIR"
while read -r sha url; do
    f=$(basename "$url")
    [ -f "$f" ] || wget -q --show-progress -c "$HF/$url"
    echo "$sha  $f" | sha256sum -c -
done <<MODELS
74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/main/qwen2.5-0.5b-instruct-q4_k_m.gguf
6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e Qwen/Qwen2.5-1.5B-Instruct-GGUF/resolve/main/qwen2.5-1.5b-instruct-q4_k_m.gguf
626b4a6678b86442240e33df819e00132d3ba7dddfe1cdc4fbb18e0a9615c62d Qwen/Qwen2.5-3B-Instruct-GGUF/resolve/main/qwen2.5-3b-instruct-q4_k_m.gguf
6f85a640a97cf2bf5b8e764087b1e83da0fdb51d7c9fab7d0fece9385611df83 bartowski/Llama-3.2-1B-Instruct-GGUF/resolve/main/Llama-3.2-1B-Instruct-Q4_K_M.gguf
MODELS

echo "llama.cpp $LLAMA_TAG in $LLAMA_DIR, models in $MODEL_DIR"
