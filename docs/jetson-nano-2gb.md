# Jetson Nano 2GB

Speed numbers only. This board has no power sensor (the INA3221 is disabled in
the device tree and tegrastats shows no power rails), so energy would need an
external USB-C meter. Running `./harness.sh` on it logs `energy: not measurable`
and still reports speed.

| | |
| ----- | ------------------------------------------------ |
| Board | Jetson Nano 2GB Developer Kit, 2 GB shared RAM   |
| OS    | JetPack 4.6.1 (L4T R32.7.1), CUDA 10.2           |
| Build | llama.cpp b5050 (commit `23106f9`), gcc-8, sm_53 |

## Building llama.cpp

Building on the board takes about two hours. We cross-compile on the Mac in an
arm64 Ubuntu 18.04 container instead, which takes about three minutes, and copy
the binaries over. The container has to match the board: glibc 2.27, CUDA 10.2
from NVIDIA's L4T apt repo, aarch64. b5050 is the last llama.cpp that works
with CUDA 10.2, and it needs four small patches:

1. a `cuda_bf16.h` shim (CUDA 10.2 has no bfloat16, so alias it onto `__half`)
2. the `vld1q_*_x4` NEON intrinsics, which gcc-8 does not have
3. `constexpr` removed from the one `__device__` variable `kvalues_iq4nl`
4. `__builtin_assume` commented out in the attention kernels (clang only)

`scp` over the board's WiFi once cut a 56 MB binary down to 42 MB without an
error. Compare sha256 on both ends.

## What fits

One short prompt, 16 tokens, 2 GB of RAM:

| Model | Settings | Result |
| ------------------- | ------------------------ | ------------------------------ |
| Qwen2.5-0.5B Q4_K_M | defaults | runs, 11.5 tok/s |
| Qwen2.5-1.5B Q4_K_M | `-c 1024`, `-ngl 99` | runs, 4.3 tok/s |
| Qwen2.5-3B Q2_K | `-c 512 -b 64 -ub 64` | runs, 2.2 tok/s, no headroom |
| Qwen2.5-3B Q3_K_M | `-c 512 -b 64 -ub 64` | out of memory |

The 3B model only runs at 2-bit with a tiny context, so 1.5B is the practical
limit here. llama.cpp's compute buffer decides what fits, not the weights, so
pass `-ub` as well as `-c`.

## Speed check

`runners/nano_bench.sh`: `llama-bench`, 64 prompt tokens in, 64 out, 10
repetitions after a warm-up, MAXN power mode, 4 threads. Logs are in
`data/nano-2gb/llamacpp_bench/`. The tokens are synthetic, so this checks the
setup and is not a workload result.

| Model | | prompt tok/s | generation tok/s |
| ------------------- | --- | ------------ | ---------------- |
| Qwen2.5-0.5B Q4_K_M | GPU | 92.0 +/- 1.3 | 10.75 +/- 0.07 |
| Qwen2.5-0.5B Q4_K_M | CPU | 65.7 +/- 6.8 | 5.85 +/- 0.21 |
| Qwen2.5-1.5B Q4_K_M | GPU | 19.5 +/- 2.1 | 3.56 +/- 0.06 |
| Qwen2.5-1.5B Q4_K_M | CPU | 14.3 +/- 3.7 | 2.24 +/- 0.03 |

The board has no clock battery. The first GPU run of the 0.5B model overlapped
a network time sync that moved the clock forward five days, which ruined one
repetition, so that run was repeated. Check that `timedatectl` says the clock
is synchronized before measuring.
