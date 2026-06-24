"""Probe what timing fields vLLM exposes on RequestOutput.

Goal: see what's available for TTFT and TPOT measurement without writing a
streaming loop.
"""

from __future__ import annotations

from vllm import LLM, SamplingParams


def main():
    llm = LLM(model="Qwen/Qwen2.5-0.5B-Instruct", max_num_seqs=4, enable_prefix_caching=True)
    outputs = llm.generate(
        ["Explain the role of the KV cache in two sentences."],
        SamplingParams(temperature=0.0, max_tokens=48),
        use_tqdm=False,
    )
    o = outputs[0]
    print("--- RequestOutput attributes ---")
    for a in sorted(dir(o)):
        if not a.startswith("_"):
            try:
                v = getattr(o, a)
                if not callable(v):
                    print(f"  {a}: {v!r}")
            except Exception as e:
                print(f"  {a}: <err {e}>")
    print()
    print("--- metrics object ---")
    m = getattr(o, "metrics", None)
    if m is None:
        print("  no metrics attribute")
    else:
        for a in sorted(dir(m)):
            if not a.startswith("_"):
                try:
                    v = getattr(m, a)
                    if not callable(v):
                        print(f"  {a}: {v!r}")
                except Exception as e:
                    print(f"  {a}: <err {e}>")


if __name__ == "__main__":
    main()
