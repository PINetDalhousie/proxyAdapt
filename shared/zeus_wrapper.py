"""Idle-subtracted Zeus wrapping.

Two pieces:

  IdleBaseline.calibrate(n=5)        does N idle windows, records mean power.
  baseline.measure(name)             context manager that wraps a workload,
                                     yields an object whose attributes fill in
                                     on context exit (wall_s, energy_j_raw,
                                     energy_j_net, energy_j_idle_share,
                                     idle_mean_w, measurement).

Use:

  from zeus_wrapper import IdleBaseline
  baseline = IdleBaseline.calibrate(n=5)
  with baseline.measure("decode") as m:
      llm.generate(...)
  print(m.energy_j_raw, m.energy_j_net, m.idle_mean_w)

The standalone script `python -m zeus_wrapper` runs calibrate and prints
the idle baseline so you can sanity-check the noise floor.
"""

from __future__ import annotations

import statistics
import time
from dataclasses import dataclass
from typing import Any

from energy import Monitor, total_joules


@dataclass
class IdleBaseline:
    idle_mean_w: float
    idle_stddev_w: float
    n_samples: int
    window_sec: float

    @classmethod
    def calibrate(cls, n: int = 5, window_sec: float = 1.0) -> "IdleBaseline":
        mon = Monitor()
        powers_w = []
        for i in range(n):
            mon.begin_window(f"_idle_{i}")
            time.sleep(window_sec)
            m = mon.end_window(f"_idle_{i}")
            powers_w.append(total_joules(m) / window_sec)
        return cls(
            idle_mean_w=statistics.mean(powers_w),
            idle_stddev_w=statistics.stdev(powers_w) if len(powers_w) > 1 else 0.0,
            n_samples=n,
            window_sec=window_sec,
        )

    def measure(self, name: str) -> "ActiveWindow":
        return ActiveWindow(self, name)

    def __str__(self) -> str:
        return (
            f"IdleBaseline(mean={self.idle_mean_w:.3f} W, "
            f"sd={self.idle_stddev_w:.3f} W, n={self.n_samples})"
        )


class ActiveWindow:
    wall_s: float = 0.0
    energy_j_raw: float = 0.0
    energy_j_idle_share: float = 0.0
    energy_j_net: float = 0.0
    measurement: Any = None

    def __init__(self, baseline: IdleBaseline, name: str):
        self._baseline = baseline
        self._name = name
        self._mon = Monitor()
        self._t0: float = 0.0

    @property
    def idle_mean_w(self) -> float:
        return self._baseline.idle_mean_w

    def __enter__(self) -> "ActiveWindow":
        self._t0 = time.perf_counter()
        self._mon.begin_window(self._name)
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        m = self._mon.end_window(self._name)
        self.wall_s = time.perf_counter() - self._t0
        self.energy_j_raw = total_joules(m)
        self.energy_j_idle_share = self._baseline.idle_mean_w * self.wall_s
        self.energy_j_net = self.energy_j_raw - self.energy_j_idle_share
        self.measurement = m

    def __str__(self) -> str:
        return (
            f"<{self._name} wall={self.wall_s:.3f}s "
            f"raw={self.energy_j_raw:.3f}J "
            f"idle={self.energy_j_idle_share:.3f}J "
            f"net={self.energy_j_net:.3f}J>"
        )


def _cli() -> None:
    print("calibrating idle baseline (5 x 1s windows)...")
    baseline = IdleBaseline.calibrate(n=5, window_sec=1.0)
    print(baseline)
    print(f"  per second: {baseline.idle_mean_w * 1000:.0f} mJ/s (idle floor)")


if __name__ == "__main__":
    _cli()
