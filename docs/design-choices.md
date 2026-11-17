# Design choices

Why each setting in the llama.cpp runs is what it is, and where it came from.

## Serving system: llama.cpp

vLLM, which the earlier runs used, does not run on the Jetson boards, so the
edge runs need something else. The two options the edge papers use are
llama.cpp directly (MELTing Point, PalmBench, Abstreiter et al., Lu et al.,
Hydra) and Ollama, which is built on llama.cpp (Husom et al., Giedra et al.,
Cloud to Edge).

We use llama.cpp because:

- it runs on all three machines from the same source: CUDA on the Orin (sm_87)
  and the RTX 8000 (sm_75), Metal on the Mac
- Hydra, where the workload comes from, uses it
- it is one layer less between the request and the GPU. Ollama adds its own
  model loading and unloading (`keep_alive`) and request handling on top of the
  same engine

The same release, `v0.6.0`, is built on every machine so the kernels match.

Switching to Ollama would not change the measurement code. The harness talks to
the serving system through one interface (`Engine` and `Session` in
`harness/core.py`): start a server for a model, send a prompt, get back token
counts and timings. llama.cpp is one class implementing that
(`harness/engines.py`). An Ollama class would call its `/api/chat` endpoint the
same way, and the meters, the workloads and the trial loop stay as they are.

## Models

Qwen2.5 0.5B, 1.5B and 3B Instruct and Llama 3.2 1B Instruct, the same families
as the vLLM runs. All are GGUF files quantized to Q4_K_M: llama.cpp's 4-bit
k-quant, which keeps a few tensors at 6-bit. Q4_K_M is what Abstreiter et al.,
Hydra and Islam et al. use, and it lets the 3B model fit on the 8 GB Orin. The
exact files and their SHA-256 are in `runners/jetson_setup.sh`, and every
machine checks them, so all three run identical weights.

## Workload: IFEval, one request at a time, up to 500 tokens

- Prompts: Google's IFEval set (541 prompts, file SHA-256 checked on
  download). Hydra (IISWC 2026, Sec. IV-B) uses it for single-user edge
  inference. The full runs use all 541; `ifeval100` is the first 100, for quick checks.
- One request at a time: Hydra runs batch 1 to match a single user on the
  device. The supervisors agreed single requests are fine (16 Oct meeting).
- Output length: up to 500 tokens, Hydra's decode budget. Hydra turns off
  early stopping so every answer is exactly 500 tokens. We let the model stop
  and cap it at 500, so the energy per request matches a real answer. On the
  Orin 25 to 36 of 100 answers reached the cap. An earlier run capped at 192
  (the value in Giedra et al.) gave the same J/token within 2%, so the cap does
  not change the cost of a token.
- Context: 1024 tokens. The longest prompt is 345 tokens, plus 500 out.
- Decoding: greedy (temperature 0), as in Hydra. Prompt caching is off, so
  every prompt pays for its own prefill.
- Template date: Llama 3.2's chat template writes today's date into the system
  prompt, so the same prompts gave different answers on different days (Llama 1B
  total tokens differ by 2% between 28 Oct and 3 Nov). The date is fixed to
  03 Nov 2026 in `harness/engines.py`. Qwen's template has no date.

## Concurrency

`ifeval-c2`, `ifeval-c4` and `ifeval-c8` send the same 541 prompts with 2, 4 or 8 clients at
once. Each client takes the next prompt when it finishes, and the server gets that many
slots (`-np`). The whole pass is one energy window, so J/token is for the pass and not per
prompt, and one pass has no spread of its own. Answers can differ a little from the
one-at-a-time runs because batching changes the arithmetic. The levels follow the batch
sizes in the group paper. On the RTX the throughput was still going up at 8, so it also
runs `ifeval-c16` and `ifeval-c32` to find where it levels off.

## Energy

| Machine | Source | Covers |
|---|---|---|
| Orin Nano Super | INA3221 `VDD_IN`, sampled every 50 ms | whole board |
| RTX 8000 | NVML power reading, sampled every 20 ms | GPU only |
| Apple M4 Pro | Apple energy counters via zeus-apple-silicon | CPU + GPU + DRAM |

Energy per trial is the integral of power over the trial. Idle power is
measured before the model loads (5 x 1 s) and subtracted.

On the RTX 8000 we sample the power reading instead of using NVML's energy
counter. Under driver 580.178.04 the counter reads 1.5 W at idle while the power
reading and `nvidia-smi` say 12 W, and 37 W against 122 W during a 33 s
llama-bench run (measured 27 Oct). The power reading follows load within about
0.1 s. The earlier vLLM runs used the counter under the previous driver, when it
gave a believable idle of 56 W with the model loaded.

On the RTX 8000 the idle measured before loading (about 12 W, P8 state) is much
lower than the card's power between requests once a model is loaded (60 to
100 W, P0 state). Net energy there includes that difference.

On macOS 27 the Apple CPU and DRAM counters only update while a root sampler is
running, so the harness keeps `sudo powermetrics` running during Mac
measurements.

The three machines measure different parts of the system, so joules should be
compared within a machine, or across machines only with that in mind.

On gpu4 the CPU package and DRAM energy can be added to the GPU reading. They come from the RAPL counters,
which only root can read, so a root shell reads them. Set `RAPL=1` and the RTX then reports
cpu+gpu+dram like the Mac. Without it the RTX is GPU only. If the counters cannot be read the energy shows
as not measurable.
