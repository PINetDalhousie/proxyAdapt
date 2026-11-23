"""Prompt sets. single, seq8 and batch8 are the shapes from the vLLM sweeps; ifeval is the edge workload."""

import hashlib
import json
import re
import urllib.request
from collections.abc import Callable
from pathlib import Path

from harness.core import Chat, EachPrompt, Open, Pool, Raw, Repeat, UpTo, Workload

SYSTEM_PROMPT = (
    "You are a helpful, careful assistant. Always answer in one sentence. "
    "Do not invent facts. If unsure, say so. "
)

USER_QUERIES = (
    "What is the capital of Iceland?",
    "What is the boiling point of water at sea level?",
    "What is the speed of light in vacuum?",
    "Who wrote Hamlet?",
    "What is the largest moon of Saturn?",
    "What is the chemical symbol for gold?",
    "What is the SI unit of force?",
    "What is the smallest prime number?",
)

_EIGHT = tuple(Raw(f"{SYSTEM_PROMPT}\n\nUser: {q}\nAssistant:") for q in USER_QUERIES)

IFEVAL_URL = "https://huggingface.co/datasets/google/IFEval/resolve/main/ifeval_input_data.jsonl"
IFEVAL_SHA256 = "6a85310ca8ce15eff755aa08a3a4ff931c7e273e7515ebb3c492ea85fd8288f2"
IFEVAL_FILE = Path.home() / ".cache" / "proxyadapt" / "ifeval_input_data.jsonl"


def ifeval_prompts() -> list[str]:
    if not IFEVAL_FILE.exists():
        IFEVAL_FILE.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(IFEVAL_URL, timeout=60) as r:
            data = r.read()
        if hashlib.sha256(data).hexdigest() != IFEVAL_SHA256:
            raise RuntimeError(f"IFEval download does not match {IFEVAL_SHA256}")
        IFEVAL_FILE.write_bytes(data)
    lines = IFEVAL_FILE.read_text().splitlines()
    return [json.loads(line)["prompt"] for line in lines if line.strip()]


def _ifeval(name: str, n: int | None) -> Workload:
    prompts = tuple(Chat(p) for p in ifeval_prompts()[:n])
    return Workload(name=name, shape=EachPrompt(prompts=prompts), budget=UpTo(500), ctx=1024)


def _ifeval_pool(name: str, n: int | None, clients: int) -> Workload:
    prompts = tuple(Chat(p) for p in ifeval_prompts()[:n])
    return Workload(name=name, shape=Pool(prompts=prompts, clients=clients), budget=UpTo(500), ctx=1024)


WORKLOADS: dict[str, Callable[[], Workload]] = {
    "single": lambda: Workload(
        name="single",
        shape=Repeat(prompts=(Raw("Explain the role of the KV cache in two sentences."),), parallel=1),
        budget=UpTo(64),
        ctx=1024,
    ),
    "seq8": lambda: Workload(
        name="seq8", shape=Repeat(prompts=_EIGHT, parallel=1), budget=UpTo(48), ctx=1024
    ),
    "batch8": lambda: Workload(
        name="batch8", shape=Repeat(prompts=_EIGHT, parallel=8), budget=UpTo(48), ctx=1024
    ),
    "ifeval100": lambda: _ifeval("ifeval100", 100),
    "ifeval": lambda: _ifeval("ifeval", None),
    "ifeval-c2": lambda: _ifeval_pool("ifeval-c2", None, 2),
    "ifeval-c4": lambda: _ifeval_pool("ifeval-c4", None, 4),
    "ifeval-c8": lambda: _ifeval_pool("ifeval-c8", None, 8),
    "ifeval-c16": lambda: _ifeval_pool("ifeval-c16", None, 16),
    "ifeval-c32": lambda: _ifeval_pool("ifeval-c32", None, 32),
    "ifeval-c64": lambda: _ifeval_pool("ifeval-c64", None, 64),
    "ifeval-c128": lambda: _ifeval_pool("ifeval-c128", None, 128),
    "ifeval16-c4": lambda: _ifeval_pool("ifeval16-c4", 16, 4),
}


def workload(name: str) -> Workload:
    if name in WORKLOADS:
        return WORKLOADS[name]()
    # ifeval<n>-rate<r>-np<slots>, e.g. ifeval100-rate0.5-np8
    m = re.fullmatch(r"ifeval(\d+)-rate([\d.]+)-np(\d+)", name)
    if not m:
        raise ValueError(f"unknown workload {name}")
    prompts = tuple(Chat(p) for p in ifeval_prompts()[: int(m[1])])
    return Workload(
        name=name, shape=Open(prompts=prompts, rate=float(m[2]), slots=int(m[3])), budget=UpTo(500), ctx=1024
    )
