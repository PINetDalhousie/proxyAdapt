"""GPU variant sweep -- single / batch+cache / batch-cache / seqs1, Zeus-instrumented."""

from __future__ import annotations

import statistics
import time
from typing import Any, TypedDict

from vllm import LLM, SamplingParams

from energy import BACKEND, Monitor, format_apple_breakdown, total_joules


class Trial(TypedDict):
    kind: str
    wall: float
    energy_j: float
    tokens: int
    j_per_token: float
    m: Any


N_TRIALS = 4
WARMUP_TRIALS = 1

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


def run_variant(v, model):
    label = v["label"]
    prompts = _prompts_for(v)
    print()
    print(f"====================== variant: {label} ======================")
    print(
        f"prompts={len(prompts)} max_num_seqs={v['max_num_seqs']} "
        f"cache={v['cache']} max_tokens={v['max_tokens']}"
    )

    llm = LLM(
        model=model,
        max_num_seqs=v["max_num_seqs"],
        enable_prefix_caching=v["cache"],
    )
    params = SamplingParams(temperature=0.0, max_tokens=v["max_tokens"])

    mon = Monitor()
    trials: list[Trial] = []
    total = WARMUP_TRIALS + N_TRIALS
    for i in range(total):
        kind = "warmup" if i < WARMUP_TRIALS else "measure"
        t0 = time.perf_counter()
        mon.begin_window(f"{label}_{i}")
        outs = llm.generate(prompts, params, use_tqdm=False)
        m = mon.end_window(f"{label}_{i}")
        wall = time.perf_counter() - t0
        n_out = sum(len(o.outputs[0].token_ids) for o in outs)
        e_j = total_joules(m)
        jpt = e_j / n_out if n_out else float("nan")
        trials.append({
            "kind": kind, "wall": wall, "energy_j": e_j,
            "tokens": n_out, "j_per_token": jpt, "m": m,
        })
        flag = " [discarded]" if kind == "warmup" else ""
        print(
            f"  trial {i + 1}/{total} ({kind:<7}) "
            f"wall={wall:.2f}s J={e_j:.2f} tok={n_out} J/tok={jpt:.4f}{flag}"
        )

    measured = [t for t in trials if t["kind"] == "measure"]
    walls = [t["wall"] for t in measured]
    energies = [t["energy_j"] for t in measured]
    jpts = [t["j_per_token"] for t in measured]
    tps = [t["tokens"] / t["wall"] for t in measured]

    print(f"\n  --- GPU (Apple Metal / MLX) summary, n={N_TRIALS} ---")
    print(f"  wall:   {statistics.mean(walls):.3f} +/- {statistics.stdev(walls):.3f} s")
    print(f"  energy: {statistics.mean(energies):.2f} +/- {statistics.stdev(energies):.2f} J")
    print(f"  tok/s:  {statistics.mean(tps):.1f} +/- {statistics.stdev(tps):.1f}")
    print(f"  J/tok:  {statistics.mean(jpts):.4f} +/- {statistics.stdev(jpts):.4f}")

    if BACKEND == "apple_iorep":
        print()
        print(format_apple_breakdown(measured[-1]["m"]))


def main():
    model = pick_model()
    print(f"\nbackend: {BACKEND}  (Apple GPU via vllm-metal / MLX)")
    print(f"model: {model}")
    print(f"trials per variant: {WARMUP_TRIALS} warmup + {N_TRIALS} measured")
    for v in VARIANTS:
        run_variant(v, model)


if __name__ == "__main__":
    main()
