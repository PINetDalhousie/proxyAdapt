"""Where the joules come from. One class per source, all behind core.Meter."""

import importlib
import itertools
import os
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Self

from harness.core import Measured, Meter, NotMeasurable, Reading, Scope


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


class Sampled:
    """Polls a power reading in a thread and integrates it over the work."""

    def __init__(self, name: str, watts: Callable[[], float], scope: Scope, interval_s: float) -> None:
        self.name = name
        self.watts = watts
        self.scope = scope
        self.interval_s = interval_s

    def _sample(self) -> tuple[float, float]:
        return time.perf_counter(), self.watts()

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
        return out, Measured(joules, self.scope)


def ina3221(volt: Path, curr: Path) -> Sampled:
    """Jetson board power from one INA3221 rail (mV x mA in sysfs)."""
    return Sampled(
        "ina3221",
        lambda: float(volt.read_text()) * float(curr.read_text()) / 1e6,
        Scope.BOARD,
        0.05,
    )


def nvml_power() -> Sampled:
    """GPU power from NVML.

    The NVML energy counter on the RTX 8000 under driver 580.178 reads about a third
    of the sampled power, so we integrate the power reading (updated every 100 ms).
    """
    nvml: Any = importlib.import_module("pynvml")  # optional install, no type stubs
    nvml.nvmlInit()
    gpu = nvml.nvmlDeviceGetHandleByIndex(0)
    return Sampled("nvml-power", lambda: nvml.nvmlDeviceGetPowerUsage(gpu) / 1000, Scope.GPU, 0.02)


RAPL_ROOT = Path("/sys/class/powercap")


def rapl_domains(root: Path = RAPL_ROOT) -> list[Path]:
    return sorted(
        d
        for d in root.glob("intel-rapl:*")
        if (d / "name").read_text().strip().split("-")[0] in ("package", "dram")
    )


class Rapl:
    """CPU package and DRAM energy from the Intel RAPL counters."""

    name = "rapl"

    def __init__(self, domains: list[Path], read: Callable[[Path], int]) -> None:
        self._files = [d / "energy_uj" for d in domains]
        self._read = read
        self._ranges = [read(d / "max_energy_range_uj") for d in domains]

    def measure[T](self, work: Callable[[], T]) -> tuple[T, Reading]:
        before = [self._read(f) for f in self._files]
        out = work()
        after = [self._read(f) for f in self._files]
        uj = sum((a - b) % r for a, b, r in zip(after, before, self._ranges, strict=True))
        return out, Measured(uj / 1e6, Scope.CPU_DRAM)


@contextmanager
def rapl(root: Path = RAPL_ROOT) -> Iterator[Meter]:
    """The counters are root-only on most kernels, so a root shell reads them for us."""
    domains = rapl_domains(root)
    if not domains:
        yield NoMeter(f"no RAPL domains under {root}")
        return
    try:
        for d in domains:
            int((d / "energy_uj").read_text())
    except PermissionError:
        pass
    else:
        yield Rapl(domains, lambda p: int(p.read_text()))
        return
    cred = Path(os.environ.get("GPU4_CRED", str(Path.home() / ".gpu4_clk.bin")))
    if not cred.is_file():
        yield NoMeter("RAPL counters need root: set GPU4_CRED to a file holding the sudo password")
        return
    shell = ["sudo", "-S", "-p", "", "sh", "-c", 'while read -r f; do cat "$f"; done']
    proc = subprocess.Popen(shell, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    stdin, stdout = proc.stdin, proc.stdout
    if stdin is None or stdout is None:
        raise RuntimeError("no pipes to the root shell")

    def read(path: Path) -> int:
        stdin.write(f"{path}\n".encode())
        stdin.flush()
        return int(stdout.readline())

    try:
        stdin.write(cred.read_bytes().rstrip(b"\n") + b"\n")
        stdin.flush()
        meter: Meter
        try:
            meter = Rapl(domains, read)
        except ValueError:
            meter = NoMeter("sudo refused to read the RAPL counters")
        yield meter
    finally:
        stdin.close()
        proc.terminate()
        proc.wait()


class Combined:
    """Runs two meters over the same work and adds their joules."""

    def __init__(self, a: Meter, b: Meter) -> None:
        self.name = f"{a.name}+{b.name}"
        self._a = a
        self._b = b

    def measure[T](self, work: Callable[[], T]) -> tuple[T, Reading]:
        (out, rb), ra = self._a.measure(lambda: self._b.measure(work))
        return out, _add(ra, rb)


def _add(a: Reading, b: Reading) -> Reading:
    if isinstance(a, NotMeasurable):
        return a
    if isinstance(b, NotMeasurable):
        return b
    if {a.scope, b.scope} != {Scope.GPU, Scope.CPU_DRAM}:
        raise ValueError(f"cannot add {a.scope} and {b.scope}")
    return Measured(a.joules + b.joules, Scope.SOC)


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
            return out, NotMeasurable(f"apple counters did not update during the trial (cpu={m.cpu_total_mj} gpu={m.gpu_mj} mJ)")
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
