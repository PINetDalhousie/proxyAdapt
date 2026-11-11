"""The boards. Each one says how it measures energy and what state it is in."""

import os
import platform
import shutil
import subprocess
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from harness.core import Machine, Meter, NotMeasurable
from harness.meters import AppleCounters, Combined, NoMeter, find_rail, ina3221, nvml_power, rapl


def _run(cmd: list[str]) -> str:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=10).stdout.strip()
    except (OSError, subprocess.TimeoutExpired):
        return ""


class Jetson:
    def __init__(self, name: str) -> None:
        self.name = name

    @contextmanager
    def meter(self) -> Iterator[Meter]:
        rail = find_rail("VDD_IN")
        yield ina3221(*rail) if rail else NoMeter("no INA3221 power monitor on this board")

    def state(self) -> dict[str, str]:
        mode = next((ln for ln in _run(["nvpmodel", "-q"]).splitlines() if "Power Mode" in ln), "")
        out = {"power_mode": mode.removeprefix("NV Power Mode:").strip() or "unknown"}
        for gpu in Path("/sys/class/devfreq").glob("*gpu*"):
            cur, lo, hi = (
                int((gpu / f).read_text()) // 1_000_000 for f in ("cur_freq", "min_freq", "max_freq")
            )
            out["gpu_clock"] = f"{cur} MHz (range {lo}-{hi}, {(gpu / 'governor').read_text().strip()})"
        return out


class AppleSilicon:
    def __init__(self, name: str) -> None:
        self.name = name

    @contextmanager
    def meter(self) -> Iterator[Meter]:
        counters = AppleCounters.start()
        if isinstance(counters, NotMeasurable):
            yield NoMeter(counters.reason)
            return
        try:
            yield counters
        finally:
            counters.close()

    def state(self) -> dict[str, str]:
        modes = {"0": "auto", "1": "low", "2": "high"}
        fields = [ln.split() for ln in _run(["pmset", "-g"]).splitlines() if "powermode" in ln]
        return {
            "power_mode": modes.get(fields[0][1], "unknown") if fields else "unknown",
            "os": f"macOS {platform.mac_ver()[0]}",
        }


class NvidiaGpu:
    def __init__(self, name: str) -> None:
        self.name = name

    @contextmanager
    def meter(self) -> Iterator[Meter]:
        try:
            gpu = nvml_power()
        except ImportError:
            yield NoMeter("pynvml is not installed: uv sync --extra nvidia")
            return
        if os.environ.get("RAPL"):
            with rapl() as cpu:
                yield Combined(gpu, cpu)
        else:
            yield gpu

    def state(self) -> dict[str, str]:
        q = _run(["nvidia-smi", "--query-gpu=name,clocks.sm", "--format=csv,noheader"])
        scope = "gpu + cpu package + dram (rapl)" if os.environ.get("RAPL") else "gpu only"
        load = " ".join(f"{x:.2f}" for x in os.getloadavg())
        return {"gpu": q or "unknown", "energy": scope, "load": load}


MACHINES: dict[str, Machine] = {
    "apple-m4": AppleSilicon("apple-m4-pro"),
    "rtx8000": NvidiaGpu("rtx-8000"),
    "orin-nano": Jetson("jetson-orin-nano"),
    "nano-2gb": Jetson("jetson-nano-2gb"),
}


def detect() -> str | None:
    if sys.platform == "darwin" and platform.machine() == "arm64":
        return "apple-m4"
    board = Path("/proc/device-tree/model")
    if board.exists():
        model = board.read_text()
        if "Orin Nano" in model:
            return "orin-nano"
        if "Jetson Nano 2GB" in model:
            return "nano-2gb"
    if shutil.which("nvidia-smi"):
        return "rtx8000"
    return None
