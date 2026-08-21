"""Batch-size sweep -- energy per token vs number of batched requests, at a fixed
clock. Zeus-instrumented, prefix cache on. Answers 'how big should the batch be?'."""

from __future__ import annotations

import os

import statistics

from vllm import LLM, SamplingParams

from energy import BACKEND
from zeus_wrapper import IdleBaseline
from prompts import get_prompts

N_TRIALS = int(os.getenv("N_TRIALS", "10"))       # >=10 for statistical significance
WARMUP_TRIALS = int(os.getenv("WARMUP_TRIALS", "1"))
IDLE_SAMPLES = 5
GPU_MEM_FRAC = 0.3
MAX_TOKENS = 128
BATCH_SIZES = [1, 2, 4, 8, 16, 24, 32, 48, 64, 96, 128]

MODEL_CHOICES = {
    "1": "Qwen/Qwen2.5-0.5B-Instruct",
    "2": "Qwen/Qwen2.5-1.5B-Instruct",
    "3": "unsloth/Llama-3.2-1B-Instruct",
}

def pick_model():
    choice = input("Selection [1/2/3]: ").strip()
    if choice not in MODEL_CHOICES:
        raise SystemExit(f"invalid choice: {choice}")
    return MODEL_CHOICES[choice]


def prompts_for(b):
    return get_prompts(b)


def run_batch(llm, params, b, baseline):
    prompts = prompts_for(b)
    print()
    print(f"====================== variant: b{b} ======================")
    print(f"batch={b} max_num_seqs={max(BATCH_SIZES)} cache=True max_tokens={MAX_TOKENS}")
    walls, e_net, jpt_net, tps = [], [], [], []
    total = WARMUP_TRIALS + N_TRIALS
    for i in range(total):
        kind = "warmup" if i < WARMUP_TRIALS else "measure"
        with baseline.measure(f"b{b}_{i}") as w:
            outs = llm.generate(prompts, params, use_tqdm=False)
        n_out = sum(len(o.outputs[0].token_ids) for o in outs)
        if kind == "measure":
            walls.append(w.wall_s)
            e_net.append(w.energy_j_net)
            jpt_net.append(w.energy_j_net / n_out if n_out else float("nan"))
            tps.append(n_out / w.wall_s if w.wall_s else float("nan"))
        flag = " [discarded]" if kind == "warmup" else ""
        print(
            f"  trial {i + 1}/{total} ({kind:<7}) wall={w.wall_s:.2f}s "
            f"J_net={w.energy_j_net:.2f} tok={n_out}{flag}"
        )
    print(f"\n  --- batch={b} summary, n={N_TRIALS} ---")
    print(f"  wall:        {statistics.mean(walls):.3f} +/- {statistics.stdev(walls):.3f} s")
    print(f"  energy_net:  {statistics.mean(e_net):.2f} +/- {statistics.stdev(e_net):.2f} J  (idle subtracted)")
    print(f"  tok/s:       {statistics.mean(tps):.1f} +/- {statistics.stdev(tps):.1f}")
    print(f"  J/tok (net): {statistics.mean(jpt_net):.4f} +/- {statistics.stdev(jpt_net):.4f}")


def main():
    model = pick_model()
    print(f"\nbackend: {BACKEND}  model: {model}")
    print(f"trials per batch: {WARMUP_TRIALS} warmup + {N_TRIALS} measured")
    print("prompt pool: Alpaca instruction subset (shared, deterministic), shared system prompt")
    print(f"\ncalibrating idle baseline ({IDLE_SAMPLES} x 1s windows)...")
    baseline = IdleBaseline.calibrate(n=IDLE_SAMPLES, window_sec=1.0)
    print(f"  {baseline}")

    kw = dict(model=model, max_num_seqs=max(BATCH_SIZES), enable_prefix_caching=True)
    if BACKEND == "nvml":
        kw["dtype"] = "half"
        kw["gpu_memory_utilization"] = GPU_MEM_FRAC
    llm = LLM(**kw)
    params = SamplingParams(temperature=0.0, max_tokens=MAX_TOKENS)

    for b in BATCH_SIZES:
        try:
            run_batch(llm, params, b, baseline)
        except Exception as e:
            print()
            print(f"====================== variant: b{b} ======================")
            print(f"  ERROR at batch={b}: {type(e).__name__}: {e}")
            print(f"  --- batch={b} OOM --- (stopping sweep)")
            break



if __name__ == "__main__":
    main()
