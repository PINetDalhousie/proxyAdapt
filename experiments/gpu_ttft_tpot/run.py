"""GPU variant sweep v2 -- adds TTFT and TPOT via 2-call estimation.

For each variant we additionally do one probe call with max_tokens=1 to
measure pure-prefill latency = TTFT (time to first token). Then in each
measured trial with max_tokens=N, TPOT = (wall - ttft) / (n_out - n_prompts).

This is the same shape Ifath/Haque and throttLL'eM use to derive TBT.
"""

from __future__ import annotations

import os

import statistics
import time
from typing import Any, TypedDict

from vllm import LLM, SamplingParams

from energy import BACKEND, format_apple_breakdown
from zeus_wrapper import IdleBaseline


class Trial(TypedDict):
    kind: str
    wall: float
    energy_j_raw: float
    energy_j_net: float
    energy_j_idle: float
    tokens: int
    j_per_token_raw: float
    j_per_token_net: float
    ttft: float
    tpot_ms: float
    m: Any


N_TRIALS = int(os.getenv("N_TRIALS", "10"))       # >=10 for statistical significance
WARMUP_TRIALS = int(os.getenv("WARMUP_TRIALS", "1"))
IDLE_SAMPLES = 5
GPU_MEM_FRAC = 0.3
GPU_LABEL = "NVIDIA CUDA" if BACKEND == "nvml" else "Apple Metal / MLX"

MODEL_CHOICES = {
    "1": "Qwen/Qwen2.5-0.5B-Instruct",
    "2": "Qwen/Qwen2.5-1.5B-Instruct",
    "3": "unsloth/Llama-3.2-1B-Instruct",
}


def pick_model():
    print("\nChoose model:")
    for k, v in MODEL_CHOICES.items():
        print(f"  {k}) {v}")
    choice = input("Selection [1/2/3]: ").strip()
    if choice not in MODEL_CHOICES:
        raise SystemExit(f"invalid choice: {choice}")
    return MODEL_CHOICES[choice]


SYSTEM_PROMPT = (
    "You are a helpful, careful assistant. Always answer in one sentence. "
    "Do not invent facts. If unsure, say so. "
)

USER_QUERIES = [
    "What is the capital of Iceland?",
    "What is the boiling point of water at sea level?",
    "What is the speed of light in vacuum?",
    "Who wrote Hamlet?",
    "What is the largest moon of Saturn?",
    "What is the chemical symbol for gold?",
    "What is the SI unit of force?",
    "What is the smallest prime number?",
]

VARIANTS = [
    {"label": "single",         "max_num_seqs": 4, "cache": True,  "max_tokens": 64, "n_prompts": 1},
    {"label": "batch_cache",    "max_num_seqs": 8, "cache": True,  "max_tokens": 48, "n_prompts": 8},
    {"label": "batch_no_cache", "max_num_seqs": 8, "cache": False, "max_tokens": 48, "n_prompts": 8},
    {"label": "seqs1",          "max_num_seqs": 1, "cache": True,  "max_tokens": 48, "n_prompts": 8},
]


def _prompts_for(v):
    if v["n_prompts"] == 1:
        return ["Explain the role of the KV cache in two sentences."]
    return [f"{SYSTEM_PROMPT}\n\nUser: {q}\nAssistant:" for q in USER_QUERIES]


def measure_ttft(llm, prompts, n_warmup=2):
    """Probe pure-prefill latency. Run max_tokens=1 a few times, return the median."""
    one_token_params = SamplingParams(temperature=0.0, max_tokens=1)
    # Discard first 1-2 calls as warmup, then measure
    samples = []
    for i in range(n_warmup + 3):
        t0 = time.perf_counter()
        llm.generate(prompts, one_token_params, use_tqdm=False)
        dt = time.perf_counter() - t0
        if i >= n_warmup:
            samples.append(dt)
    return statistics.median(samples)


def run_variant(v, model, baseline):
    label = v["label"]
    prompts = _prompts_for(v)
    n_prompts = len(prompts)
    print()
    print(f"====================== variant: {label} ======================")
    print(
        f"prompts={n_prompts} max_num_seqs={v['max_num_seqs']} "
        f"cache={v['cache']} max_tokens={v['max_tokens']}"
    )

    kw = dict(model=model, max_num_seqs=v["max_num_seqs"], enable_prefix_caching=v["cache"])
    if BACKEND == "nvml":
        kw["dtype"] = "half"  # turing has no bf16
        kw["gpu_memory_utilization"] = GPU_MEM_FRAC
    llm = LLM(**kw)
    params = SamplingParams(temperature=0.0, max_tokens=v["max_tokens"])

    print("  probing TTFT (max_tokens=1 x 5)...")
    ttft = measure_ttft(llm, prompts)
    print(f"  TTFT estimate: {ttft * 1000:.1f} ms")

    trials: list[Trial] = []
    total = WARMUP_TRIALS + N_TRIALS
    for i in range(total):
        kind = "warmup" if i < WARMUP_TRIALS else "measure"
        with baseline.measure(f"{label}_{i}") as w:
            outs = llm.generate(prompts, params, use_tqdm=False)
        n_out = sum(len(o.outputs[0].token_ids) for o in outs)
        jpt_raw = w.energy_j_raw / n_out if n_out else float("nan")
        jpt_net = w.energy_j_net / n_out if n_out else float("nan")
        decode_tokens = max(n_out - n_prompts, 1)
        tpot_ms = (w.wall_s - ttft) * 1000.0 / decode_tokens
        trials.append({
            "kind": kind, "wall": w.wall_s,
            "energy_j_raw": w.energy_j_raw,
            "energy_j_net": w.energy_j_net,
            "energy_j_idle": w.energy_j_idle_share,
            "tokens": n_out,
            "j_per_token_raw": jpt_raw,
            "j_per_token_net": jpt_net,
            "ttft": ttft, "tpot_ms": tpot_ms, "m": w.measurement,
        })
        flag = " [discarded]" if kind == "warmup" else ""
        print(
            f"  trial {i + 1}/{total} ({kind:<7}) "
            f"wall={w.wall_s:.2f}s J_raw={w.energy_j_raw:.2f} J_net={w.energy_j_net:.2f} "
            f"tok={n_out} J/tok_net={jpt_net:.4f} TPOT={tpot_ms:.1f}ms{flag}"
        )

    measured = [t for t in trials if t["kind"] == "measure"]
    walls = [t["wall"] for t in measured]
    e_raw = [t["energy_j_raw"] for t in measured]
    e_net = [t["energy_j_net"] for t in measured]
    jpt_raw = [t["j_per_token_raw"] for t in measured]
    jpt_net = [t["j_per_token_net"] for t in measured]
    tps = [t["tokens"] / t["wall"] for t in measured]
    tpots = [t["tpot_ms"] for t in measured]

    print(f"\n  --- GPU ({GPU_LABEL}) summary, n={N_TRIALS} ---")
    print(f"  wall:        {statistics.mean(walls):.3f} +/- {statistics.stdev(walls):.3f} s")
    print(f"  energy_raw:  {statistics.mean(e_raw):.2f} +/- {statistics.stdev(e_raw):.2f} J")
    print(f"  energy_net:  {statistics.mean(e_net):.2f} +/- {statistics.stdev(e_net):.2f} J  (idle subtracted)")
    print(f"  tok/s:       {statistics.mean(tps):.1f} +/- {statistics.stdev(tps):.1f}")
    print(f"  J/tok (raw): {statistics.mean(jpt_raw):.4f} +/- {statistics.stdev(jpt_raw):.4f}")
    print(f"  J/tok (net): {statistics.mean(jpt_net):.4f} +/- {statistics.stdev(jpt_net):.4f}")
    print(f"  TTFT:        {ttft * 1000:.1f} ms (median of 3 probes)")
    print(f"  TPOT:        {statistics.mean(tpots):.2f} +/- {statistics.stdev(tpots):.2f} ms")

    if BACKEND == "apple_iorep":
        print()
        print(format_apple_breakdown(measured[-1]["m"]))


def main():
    model = pick_model()
    print(f"\nbackend: {BACKEND}  ({GPU_LABEL})")
    print(f"model: {model}")
    print(f"trials per variant: {WARMUP_TRIALS} warmup + {N_TRIALS} measured (+ 5 TTFT probes)")
    print(f"\ncalibrating idle baseline ({IDLE_SAMPLES} x 1s windows)...")
    baseline = IdleBaseline.calibrate(n=IDLE_SAMPLES, window_sec=1.0)
    print(f"  {baseline}  ({baseline.idle_mean_w * 1000:.0f} mJ/s idle floor)")
    for v in VARIANTS:
        run_variant(v, model, baseline)


if __name__ == "__main__":
    main()
