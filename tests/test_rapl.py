from pathlib import Path

import pytest

from harness.core import Measured, NotMeasurable, Reading, Scope
from harness.meters import Combined, NoMeter, rapl, rapl_domains

from collections.abc import Callable


def make_root(root: Path) -> Path:
    for d, name in (("intel-rapl:0", "package-0"), ("intel-rapl:0:0", "dram"), ("intel-rapl:0:1", "core")):
        p = root / d
        p.mkdir(parents=True)
        (p / "name").write_text(name + "\n")
        (p / "energy_uj").write_text("100\n")
        (p / "max_energy_range_uj").write_text("1000\n")
    return root


class Fixed:
    def __init__(self, name: str, joules: float, scope: Scope) -> None:
        self.name = name
        self.reading = Measured(joules, scope)
        self.calls = 0

    def measure[T](self, work: Callable[[], T]) -> tuple[T, Reading]:
        self.calls += 1
        return work(), self.reading


def test_only_packages_and_dram_are_read(tmp_path: Path) -> None:
    root = make_root(tmp_path)
    assert [d.name for d in rapl_domains(root)] == ["intel-rapl:0", "intel-rapl:0:0"]


def test_package_and_dram_add_up(tmp_path: Path) -> None:
    root = make_root(tmp_path)

    def work() -> int:
        (root / "intel-rapl:0" / "energy_uj").write_text("400\n")
        (root / "intel-rapl:0:0" / "energy_uj").write_text("150\n")
        return 7

    with rapl(root) as meter:
        out, reading = meter.measure(work)
    assert out == 7
    assert isinstance(reading, Measured) and reading.scope == Scope.CPU_DRAM
    assert reading.joules == pytest.approx(350e-6)


def test_counter_wrap_is_handled(tmp_path: Path) -> None:
    root = make_root(tmp_path)
    (root / "intel-rapl:0" / "energy_uj").write_text("900\n")

    def work() -> None:
        (root / "intel-rapl:0" / "energy_uj").write_text("100\n")

    with rapl(root) as meter:
        _, reading = meter.measure(work)
    assert isinstance(reading, Measured) and reading.joules == pytest.approx(200e-6)


def test_no_domains_is_not_measurable(tmp_path: Path) -> None:
    with rapl(tmp_path) as meter:
        _, reading = meter.measure(lambda: None)
    assert isinstance(reading, NotMeasurable)


def test_unreadable_counters_do_not_fall_back_quietly(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = make_root(tmp_path)
    (root / "intel-rapl:0" / "energy_uj").chmod(0)
    monkeypatch.setenv("GPU4_CRED", str(tmp_path / "missing"))
    with rapl(root) as meter:
        _, reading = meter.measure(lambda: None)
    assert isinstance(reading, NotMeasurable) and "root" in reading.reason


def test_combined_adds_joules_and_runs_the_work_once() -> None:
    gpu, cpu = Fixed("g", 10.0, Scope.GPU), Fixed("c", 2.0, Scope.CPU_DRAM)
    runs: list[int] = []
    out, reading = Combined(gpu, cpu).measure(lambda: runs.append(1) or "done")
    assert out == "done" and runs == [1] and gpu.calls == cpu.calls == 1
    assert reading == Measured(12.0, Scope.SOC)


def test_combined_passes_on_a_missing_reading() -> None:
    cpu = Fixed("c", 2.0, Scope.CPU_DRAM)
    assert Combined(NoMeter("x"), cpu).measure(lambda: 1)[1] == NotMeasurable("x")
    assert Combined(cpu, NoMeter("y")).measure(lambda: 1)[1] == NotMeasurable("y")


def test_combined_refuses_the_wrong_scopes() -> None:
    with pytest.raises(ValueError):
        Combined(Fixed("a", 1.0, Scope.GPU), Fixed("b", 1.0, Scope.GPU)).measure(lambda: None)
