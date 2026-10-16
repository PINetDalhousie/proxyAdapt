"""Where the joules come from. One class per source, all behind core.Meter."""

import importlib
import itertools
import os
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, Self

from harness.core import Measured, NotMeasurable, Reading, Scope


class NoMeter:
    name = "none"

    def __init__(self, reason: str) -> None:
        self.reason = reason

    def measure[T](self, work: Callable[[], T]) -> tuple[T, Reading]:
        return work(), NotMeasurable(self.reason)


def find_rail(label: str) -> tuple[Path, Path] | None:
    for label_file in Path("/sys/bus/i2c/drivers").glob("ina3221*/*/hwmon/hwmon*/in*_label"):
        if label_file.read_text().strip() == label:
            n = label_file.name.removeprefix("in").removesuffix("_label")
            return label_file.with_name(f"in{n}_input"), label_file.with_name(f"curr{n}_input")
    return None


class Ina3221:
    """Jetson board power: samples one rail's mV and mA from sysfs and integrates."""

    name = "ina3221"

    def __init__(self, volt: Path, curr: Path, interval_s: float = 0.05) -> None:
        self.volt = volt
        self.curr = curr
        self.interval_s = interval_s

    def _sample(self) -> tuple[float, float]:
        watts = float(self.volt.read_text()) * float(self.curr.read_text()) / 1e6
        return time.perf_counter(), watts

    def measure[T](self, work: Callable[[], T]) -> tuple[T, Reading]:
        samples = [self._sample()]
        stop = threading.Event()

        def loop() -> None:
            while not stop.wait(self.interval_s):
                samples.append(self._sample())

        thread = threading.Thread(target=loop, daemon=True)
        thread.start()
        try:
            out = work()
        finally:
            stop.set()
            thread.join()
        samples.append(self._sample())
        joules = sum((w0 + w1) / 2 * (t1 - t0) for (t0, w0), (t1, w1) in itertools.pairwise(samples))
        return out, Measured(joules, Scope.BOARD)


class ZeusNvml:
    name = "zeus-nvml"

    def __init__(self) -> None:
        zeus: Any = importlib.import_module("zeus.monitor")  # optional install, no type stubs
        self._mon: Any = zeus.ZeusMonitor()

    def measure[T](self, work: Callable[[], T]) -> tuple[T, Reading]:
        self._mon.begin_window("w")
        out = work()
        m = self._mon.end_window("w")
        return out, Measured(float(m.total_energy), Scope.GPU)


def _sudo() -> list[str] | NotMeasurable:
    if subprocess.run(["sudo", "-n", "true"], capture_output=True).returncode == 0:
        return ["sudo", "-n"]
    if os.environ.get("SUDO_ASKPASS"):
        return ["sudo", "-A"]
    if sys.stdin.isatty() and subprocess.run(["sudo", "-v"]).returncode == 0:
        return ["sudo", "-n"]
    return NotMeasurable("powermetrics needs sudo: run in a terminal or set SUDO_ASKPASS")


def _spin() -> None:
    end = time.perf_counter() + 0.3
    while time.perf_counter() < end:
        pass


class AppleCounters:
    """CPU + GPU + DRAM energy from Apple's counters, read through zeus-apple-silicon.

    macOS 27 only refreshes the CPU and DRAM counters when a root sampler asks for
    them, so a `sudo powermetrics` runs next to the meter for as long as it is open.
    """

    name = "zeus-apple"

    def __init__(self, monitor: Any, keepalive: subprocess.Popen[bytes]) -> None:
        self._mon = monitor
        self._keepalive = keepalive

    @classmethod
    def start(cls, refresh_ms: int = 50) -> Self | NotMeasurable:
        try:
            zeus: Any = importlib.import_module("zeus_apple_silicon")  # no type stubs
        except ImportError:
            return NotMeasurable("zeus-apple-silicon is not installed: uv sync --extra apple")
        sudo = _sudo()
        if isinstance(sudo, NotMeasurable):
            return sudo
        cmd = [*sudo, "powermetrics", "--samplers", "cpu_power", "-i", str(refresh_ms), "-b", "0"]
        keepalive = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=0)
        out = keepalive.stdout
        if out is None or not out.read(1):
            keepalive.wait()
            return NotMeasurable("powermetrics did not start (sudo refused?)")
        threading.Thread(target=_drain, args=(out,), daemon=True).start()

        meter = cls(zeus.AppleEnergyMonitor(), keepalive)
        if not all(meter._window(_spin).cpu_total_mj for _ in range(3)):
            meter.close()
            return NotMeasurable("apple cpu counters are not updating, even with powermetrics running")
        return meter

    def _window[T](self, work: Callable[[], T]) -> Any:
        self._mon.begin_window("w")
        work()
        return self._mon.end_window("w")

    def measure[T](self, work: Callable[[], T]) -> tuple[T, Reading]:
        self._mon.begin_window("w")
        out = work()
        m = self._mon.end_window("w")
        if not m.gpu_mj or not m.cpu_total_mj:
            return out, NotMeasurable("apple counters did not update during the trial, it is too short")
        return out, Measured((m.cpu_total_mj + m.gpu_mj + (m.dram_mj or 0)) / 1000, Scope.SOC)

    def close(self) -> None:
        # powermetrics runs as root and cannot be signalled; it exits when its pipe closes
        if self._keepalive.stdout is not None:
            self._keepalive.stdout.close()
        self._keepalive.wait(timeout=10)


def _drain(out: Any) -> None:
    try:
        while out.read(1 << 16):
            pass
    except (OSError, ValueError):
        pass
