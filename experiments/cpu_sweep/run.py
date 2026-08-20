"""CPU variant sweep via transformers - no vLLM, CPU-only inference.

CAVEAT: this compares vLLM-on-GPU against transformers-on-CPU, so the energy
gap includes runtime overhead, not just hardware. For an apples-to-apples
hardware comparison use NVML on a server that has both CPU and GPU.
"""

from __future__ import annotations

import os

import statistics
from typing import Any, TypedDict

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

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
    m: Any


N_TRIALS = int(os.getenv("N_TRIALS", "10"))       # >=10 for statistical significance
WARMUP_TRIALS = int(os.getenv("WARMUP_TRIALS", "1"))
IDLE_SAMPLES = 5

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
    {"label": "single",         "use_cache": True,  "max_tokens": 64, "n_prompts": 1,
     "note": "max_num_seqs irrelevant on transformers"},
    {"label": "batch_cache",    "use_cache": True,  "max_tokens": 48, "n_prompts": 8,
     "note": "8 prompts sequentially, KV cache on"},
    {"label": "batch_no_cache", "use_cache": False, "max_tokens": 48, "n_prompts": 8,
     "note": "KV cache disabled, full recompute every step - SLOW"},
    {"label": "seqs1",          "use_cache": True,  "max_tokens": 48, "n_prompts": 8,
     "note": "identical to batch_cache on transformers - no parallel batching"},
]


def _prompts_for(v):
    if v["n_prompts"] == 1:
        return ["Explain the role of the KV cache in two sentences."]
    return [f"{SYSTEM_PROMPT}\n\nUser: {q}\nAssistant:" for q in USER_QUERIES]


def run_variant(v, model, tokenizer, baseline):
    label = v["label"]
    prompts = _prompts_for(v)
    print()
    print(f"====================== variant: {label} ======================")
    print(
        f"prompts={len(prompts)} use_cache={v['use_cache']} "
        f"max_tokens={v['max_tokens']}  ({v['note']})"
    )

    inputs = [tokenizer(p, return_tensors="pt") for p in prompts]

    trials: list[Trial] = []
    total = WARMUP_TRIALS + N_TRIALS
    for i in range(total):
        kind = "warmup" if i < WARMUP_TRIALS else "measure"
        with baseline.measure(f"{label}_{i}") as w:
            n_out = 0
            for inp in inputs:
                ids = inp["input_ids"]
                with torch.no_grad():
                    out = model.generate(
                        ids,
                        max_new_tokens=v["max_tokens"],
                        do_sample=False,
                        use_cache=v["use_cache"],
                        pad_token_id=tokenizer.eos_token_id,
                    )
                n_out += out.shape[1] - ids.shape[1]
        jpt_raw = w.energy_j_raw / n_out if n_out else float("nan")
        jpt_net = w.energy_j_net / n_out if n_out else float("nan")
        trials.append({
            "kind": kind, "wall": w.wall_s,
            "energy_j_raw": w.energy_j_raw,
            "energy_j_net": w.energy_j_net,
            "energy_j_idle": w.energy_j_idle_share,
            "tokens": n_out,
            "j_per_token_raw": jpt_raw,
            "j_per_token_net": jpt_net,
            "m": w.measurement,
        })
        flag = " [discarded]" if kind == "warmup" else ""
        print(
            f"  trial {i + 1}/{total} ({kind:<7}) "
            f"wall={w.wall_s:.2f}s "
            f"J_raw={w.energy_j_raw:.2f} J_idle={w.energy_j_idle_share:.2f} J_net={w.energy_j_net:.2f} "
            f"tok={n_out} J/tok_net={jpt_net:.4f}{flag}"
        )

    measured = [t for t in trials if t["kind"] == "measure"]
    walls = [t["wall"] for t in measured]
    e_raw = [t["energy_j_raw"] for t in measured]
    e_net = [t["energy_j_net"] for t in measured]
    jpt_raw = [t["j_per_token_raw"] for t in measured]
    jpt_net = [t["j_per_token_net"] for t in measured]
    tps = [t["tokens"] / t["wall"] for t in measured]

    print(f"\n  --- CPU (transformers on CPU) summary, n={N_TRIALS} ---")
    print(f"  wall:        {statistics.mean(walls):.3f} +/- {statistics.stdev(walls):.3f} s")
    print(f"  energy_raw:  {statistics.mean(e_raw):.2f} +/- {statistics.stdev(e_raw):.2f} J")
    print(f"  energy_net:  {statistics.mean(e_net):.2f} +/- {statistics.stdev(e_net):.2f} J  (idle subtracted)")
    print(f"  tok/s:       {statistics.mean(tps):.1f} +/- {statistics.stdev(tps):.1f}")
    print(f"  J/tok (raw): {statistics.mean(jpt_raw):.4f} +/- {statistics.stdev(jpt_raw):.4f}")
    print(f"  J/tok (net): {statistics.mean(jpt_net):.4f} +/- {statistics.stdev(jpt_net):.4f}")

    if BACKEND == "apple_iorep":
        print()
        print(format_apple_breakdown(measured[-1]["m"]))


def main():
    model_name = pick_model()
    print(f"\nbackend: {BACKEND}  (CPU via transformers, bf16)")
    print(f"model: {model_name}")
    print(f"trials per variant: {WARMUP_TRIALS} warmup + {N_TRIALS} measured")
    print(f"loading {model_name} on CPU (takes a few seconds)...")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.bfloat16,
        device_map="cpu",
    )
    model.eval()
    print("model loaded.")

    print(f"\ncalibrating idle baseline ({IDLE_SAMPLES} x 1s windows)...")
    baseline = IdleBaseline.calibrate(n=IDLE_SAMPLES, window_sec=1.0)
    print(f"  {baseline}  ({baseline.idle_mean_w * 1000:.0f} mJ/s idle floor)")

    for v in VARIANTS:
        run_variant(v, model, tokenizer, baseline)


if __name__ == "__main__":
    main()
