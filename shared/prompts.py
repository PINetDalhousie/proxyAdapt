"""Prompt pool -- deterministic sample from the Stanford Alpaca instruction set.

Alpaca is the standard single-turn instruction-following benchmark (52k prompts,
Taori et al. 2023); we use a fixed random subset so every experiment and both
machines see the identical prompts. Instruction-only entries (no `input` field),
3-40 words, so the workload is short-output assistant-style requests -- the local
inference scenario we target. Downloaded once to HF_HOME; no `datasets` dependency.
"""

import json
import os
import random
import urllib.request

_URL = "https://raw.githubusercontent.com/tatsu-lab/stanford_alpaca/main/alpaca_data.json"
_CACHE = os.path.join(
    os.environ.get("HF_HOME", os.path.expanduser("~/.cache")), "alpaca_data.json"
)

SYSTEM_PROMPT = (
    "You are a helpful, careful assistant. Always answer in one sentence. "
    "Do not invent facts. If unsure, say so. "
)

_POOL_SIZE = 256   # fixed superset; get_prompts(n) returns the first n, so pools nest


def _load():
    if not os.path.exists(_CACHE):
        os.makedirs(os.path.dirname(_CACHE), exist_ok=True)
        urllib.request.urlretrieve(_URL, _CACHE)
    with open(_CACHE) as f:
        return json.load(f)


def _fixed_pool(seed=0):
    data = _load()
    pool = [
        d["instruction"].strip()
        for d in data
        if not d.get("input", "").strip() and 3 <= len(d["instruction"].split()) <= 40
    ]
    return random.Random(seed).sample(pool, _POOL_SIZE)


def get_prompts(n, seed=0):
    """n formatted single-turn Alpaca prompts; deterministic and nested by seed."""
    picks = _fixed_pool(seed)[:n]
    return [f"{SYSTEM_PROMPT}\n\nUser: {q}\nAssistant:" for q in picks]


if __name__ == "__main__":
    ps = get_prompts(8)
    print(f"loaded pool, {len(ps)} sample prompts:")
    for p in ps:
        print("  -", p.split("User: ", 1)[1].split("\nAssistant")[0])
