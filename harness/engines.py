"""Serving systems. Each one starts a server and times requests from the client side."""

import json
import subprocess
import time
import urllib.request
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import TypedDict, assert_never

from harness.core import Budget, Chat, Completion, Exactly, Prompt, Raw, Session, UpTo

TEMPLATE_DATE = "03 Nov 2026"


class _Chunk(TypedDict, total=False):
    content: str
    stop: bool
    tokens_predicted: int
    tokens_evaluated: int


class _Delta(TypedDict, total=False):
    content: str | None


class _Choice(TypedDict, total=False):
    delta: _Delta


class _Usage(TypedDict):
    prompt_tokens: int
    completion_tokens: int


class _ChatChunk(TypedDict, total=False):
    choices: list[_Choice]
    usage: _Usage


class _LlamaSession:
    def __init__(self, url: str) -> None:
        self.url = url

    def generate(self, prompt: Prompt, budget: Budget) -> Completion:
        match budget:
            case UpTo(tokens=n):
                ignore_eos = False
            case Exactly(tokens=n):
                ignore_eos = True
            case _ as unreachable:
                assert_never(unreachable)
        match prompt:
            case Raw(text=text):
                return self._raw(text, n, ignore_eos)
            case Chat(text=text):
                return self._chat(text, n, ignore_eos)
            case _ as unreachable:
                assert_never(unreachable)

    def _raw(self, text: str, max_tokens: int, ignore_eos: bool) -> Completion:
        body: dict[str, object] = {
            "prompt": text,
            "n_predict": max_tokens,
            "ignore_eos": ignore_eos,
            "temperature": 0.0,
            "cache_prompt": False,
            "stream": True,
        }
        first: float | None = None
        last: _Chunk = {}
        t0 = time.perf_counter()
        for chunk in self._events("/completion", body):
            c: _Chunk = json.loads(chunk)
            if first is None and c.get("content"):
                first = time.perf_counter()
            if c.get("stop"):
                last = c
        if first is None or "tokens_predicted" not in last or "tokens_evaluated" not in last:
            raise RuntimeError(f"llama-server returned no tokens for {text[:40]!r}")
        return Completion(
            prompt_tokens=last["tokens_evaluated"],
            output_tokens=last["tokens_predicted"],
            ttft_s=first - t0,
            total_s=time.perf_counter() - t0,
        )

    def _chat(self, text: str, max_tokens: int, ignore_eos: bool) -> Completion:
        body: dict[str, object] = {
            "messages": [{"role": "user", "content": text}],
            "max_tokens": max_tokens,
            "ignore_eos": ignore_eos,
            "temperature": 0.0,
            "cache_prompt": False,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        first: float | None = None
        usage: _Usage | None = None
        t0 = time.perf_counter()
        for chunk in self._events("/v1/chat/completions", body):
            c: _ChatChunk = json.loads(chunk)
            choices = c.get("choices") or []
            if first is None and choices and choices[0].get("delta", {}).get("content"):
                first = time.perf_counter()
            if "usage" in c:
                usage = c["usage"]
        if first is None or usage is None:
            raise RuntimeError(f"llama-server returned no tokens for {text[:40]!r}")
        return Completion(
            prompt_tokens=usage["prompt_tokens"],
            output_tokens=usage["completion_tokens"],
            ttft_s=first - t0,
            total_s=time.perf_counter() - t0,
        )

    def _events(self, path: str, body: dict[str, object]) -> Iterator[bytes]:
        req = urllib.request.Request(
            f"{self.url}{path}", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}
        )
        with urllib.request.urlopen(req, timeout=1800) as resp:
            for line in resp:
                if line.startswith(b"data: ") and not line.startswith(b"data: [DONE]"):
                    yield line[6:]


class LlamaServer:
    name = "llama.cpp"

    def __init__(self, binary: Path, gpu_layers: int = 99, port: int = 8089) -> None:
        self.binary = binary
        self.gpu_layers = gpu_layers
        self.port = port

    @contextmanager
    def serve(self, model: Path, ctx: int, slots: int) -> Iterator[Session]:
        url = f"http://127.0.0.1:{self.port}"
        # llama-server splits -c evenly across the -np slots
        cmd = [str(self.binary), "-m", str(model), "--host", "127.0.0.1", "--port", str(self.port)]
        cmd += ["-c", str(ctx * slots), "-np", str(slots), "-ngl", str(self.gpu_layers)]
        cmd += ["--chat-template-kwargs", json.dumps({"date_string": TEMPLATE_DATE})]
        proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            for _ in range(600):
                if proc.poll() is not None:
                    raise RuntimeError(f"llama-server exited with {proc.returncode}")
                try:
                    with urllib.request.urlopen(f"{url}/health", timeout=1) as r:
                        if r.status == 200:
                            break
                except OSError:
                    time.sleep(1)
            else:
                raise RuntimeError("llama-server did not come up in 10 minutes")
            yield _LlamaSession(url)
        finally:
            proc.terminate()
            proc.wait()
