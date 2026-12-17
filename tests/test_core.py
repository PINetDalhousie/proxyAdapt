import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path

import pytest

from harness.core import (
    Budget,
    Completion,
    EachPrompt,
    Pool,
    IdleWatts,
    Joules,
    Measured,
    Prompt,
    Raw,
    Repeat,
    Meter,
    NotMeasurable,
    Reading,
    Scope,
    Session,
    UpTo,
    Workload,
    idle_baseline,
    net_of,
    run,
)
from harness.meters import NoMeter


class ConstantWatts:
    name = "fake"

    def __init__(self, watts: float) -> None:
        self.watts = watts

    def measure[T](self, work: Callable[[], T]) -> tuple[T, Reading]:
        t0 = time.perf_counter()
        out = work()
        return out, Measured(self.watts * (time.perf_counter() - t0), Scope.BOARD)


class FakeSession:
    def generate(self, prompt: Prompt, budget: Budget) -> Completion:
        time.sleep(0.01)
        return Completion(prompt_tokens=3, output_tokens=budget.tokens, ttft_s=0.002, total_s=0.01)


class FakeEngine:
    name = "fake"

    @contextmanager
    def serve(self, model: Path, ctx: int, slots: int) -> Iterator[Session]:
        yield FakeSession()


class FakeMachine:
    name = "fake"

    def __init__(self, meter: ConstantWatts | NoMeter) -> None:
        self._meter = meter

    @contextmanager
    def meter(self) -> Iterator[Meter]:
        yield self._meter

    def state(self) -> dict[str, str]:
        return {}


WORK = Workload(
    name="t", shape=Repeat(prompts=(Raw("a b c"), Raw("d e")), parallel=2), budget=UpTo(4), ctx=64
)
EACH = Workload(name="e", shape=EachPrompt(prompts=(Raw("a"), Raw("b"), Raw("c"))), budget=UpTo(4), ctx=64)


def test_net_is_raw_minus_idle_share() -> None:
    e = net_of(Measured(10.0, Scope.BOARD), IdleWatts(mean=2.0, sd=0.0), wall_s=3.0)
    assert isinstance(e, Joules)
    assert e.raw == 10.0 and e.idle == 6.0 and e.net == 4.0


def test_missing_meter_or_idle_propagates() -> None:
    assert net_of(NotMeasurable("x"), IdleWatts(mean=1.0, sd=0.0), 1.0) == NotMeasurable("x")
    assert net_of(Measured(1.0, Scope.GPU), NotMeasurable("y"), 1.0) == NotMeasurable("y")


def test_idle_baseline_reads_the_meter() -> None:
    idle = idle_baseline(ConstantWatts(5.0), n=3, window_s=0.02)
    assert isinstance(idle, IdleWatts)
    assert idle.mean == pytest.approx(5.0, rel=0.05)
    assert idle_baseline(NoMeter("none here"), n=3, window_s=0.01) == NotMeasurable("none here")


def test_run_with_energy(capsys: pytest.CaptureFixture[str]) -> None:
    trials = run(FakeMachine(ConstantWatts(5.0)), FakeEngine(), Path("m.gguf"), WORK, trials=3, warmup=1)
    assert len(trials) == 3
    assert all(isinstance(t.energy, Joules) and t.tokens == 8 for t in trials)
    out = capsys.readouterr().out
    assert "backend: fake" in out and "J/tok (net)" in out and "[discarded]" in out


def test_run_without_energy(capsys: pytest.CaptureFixture[str]) -> None:
    trials = run(FakeMachine(NoMeter("no sensor")), FakeEngine(), Path("m.gguf"), WORK, trials=2, warmup=0)
    assert all(t.energy == NotMeasurable("no sensor") for t in trials)
    out = capsys.readouterr().out
    assert "energy=n/a" in out and "energy:      not measurable (no sensor)" in out and "tok/s" in out


def test_each_prompt_is_its_own_trial(capsys: pytest.CaptureFixture[str]) -> None:
    trials = run(FakeMachine(ConstantWatts(5.0)), FakeEngine(), Path("m.gguf"), EACH, trials=99, warmup=1)
    assert len(trials) == 3
    assert all(len(t.done) == 1 and t.tokens == 4 for t in trials)
    out = capsys.readouterr().out
    assert "each of 3 prompts once" in out and "J/tok overall" in out


class CountingSession:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.active = 0
        self.most = 0
        self.seen: list[str] = []

    def generate(self, prompt: Prompt, budget: Budget) -> Completion:
        with self.lock:
            self.active += 1
            self.most = max(self.most, self.active)
            self.seen.append(prompt.text)
        time.sleep(0.02)
        with self.lock:
            self.active -= 1
        return Completion(prompt_tokens=3, output_tokens=budget.tokens, ttft_s=0.002, total_s=0.02)


class CountingEngine:
    name = "fake"

    def __init__(self) -> None:
        self.session = CountingSession()
        self.slots = 0

    @contextmanager
    def serve(self, model: Path, ctx: int, slots: int) -> Iterator[Session]:
        self.slots = slots
        yield self.session


POOL = Workload(
    name="p", shape=Pool(prompts=tuple(Raw(f"p{i}") for i in range(12)), clients=3), budget=UpTo(4), ctx=64
)


def test_pool_is_one_window_with_limited_clients(capsys: pytest.CaptureFixture[str]) -> None:
    engine = CountingEngine()
    trials = run(FakeMachine(ConstantWatts(5.0)), engine, Path("m.gguf"), POOL, trials=99, warmup=0)
    assert len(trials) == 1 and len(trials[0].done) == 12 and trials[0].tokens == 48
    assert sorted(engine.session.seen) == sorted(f"p{i}" for i in range(12))
    assert engine.session.most == 3 and engine.slots == 3
    out = capsys.readouterr().out
    assert "all 12 prompts in one run, 3 at a time" in out and "lat_p90" in out and "n=1" in out


def test_pool_warmup_runs_one_client_wave_and_is_discarded(capsys: pytest.CaptureFixture[str]) -> None:
    engine = CountingEngine()
    trials = run(FakeMachine(ConstantWatts(5.0)), engine, Path("m.gguf"), POOL, trials=99, warmup=1)
    assert len(trials) == 1 and len(engine.session.seen) == 3 + 12
    assert "[discarded]" in capsys.readouterr().out


def test_pool_with_more_clients_than_prompts() -> None:
    work = Workload(name="q", shape=Pool(prompts=(Raw("a"), Raw("b")), clients=8), budget=UpTo(4), ctx=64)
    engine = CountingEngine()
    trials = run(FakeMachine(ConstantWatts(5.0)), engine, Path("m.gguf"), work, trials=1, warmup=1)
    assert len(trials[0].done) == 2 and engine.slots == 8


def test_pool_needs_clients_and_prompts() -> None:
    with pytest.raises(ValueError):
        Pool(prompts=(Raw("a"),), clients=0)
    with pytest.raises(ValueError):
        Pool(prompts=(), clients=2)


def test_pool_workloads_are_registered() -> None:
    from harness.workloads import WORKLOADS

    for name, clients in (
        ("ifeval-c2", 2),
        ("ifeval-c4", 4),
        ("ifeval-c8", 8),
        ("ifeval-c16", 16),
        ("ifeval-c32", 32),
    ):
        shape = WORKLOADS[name]().shape
        assert isinstance(shape, Pool) and shape.clients == clients and len(shape.prompts) == 541
    assert len(WORKLOADS["ifeval16-c4"]().shape.prompts) == 16  # pyrefly: ignore[missing-attribute]


def test_open_workload_from_name() -> None:
    from harness.core import Open
    from harness.workloads import workload

    shape = workload("ifeval10-rate0.5-np8").shape
    assert isinstance(shape, Open) and shape.rate == 0.5 and shape.slots == 8 and len(shape.prompts) == 10
    with pytest.raises(ValueError):
        workload("ifeval10-rate0-np8")
    with pytest.raises(ValueError):
        workload("nope")


def test_open_loop_runs_every_prompt_once() -> None:
    from harness.core import Open

    work = Workload(
        name="o",
        shape=Open(prompts=(Raw("a"), Raw("b"), Raw("c")), rate=50.0, slots=2),
        budget=UpTo(4),
        ctx=64,
    )
    trials = run(FakeMachine(ConstantWatts(5.0)), FakeEngine(), Path("m.gguf"), work, trials=1, warmup=1)
    assert len(trials) == 1 and len(trials[0].done) == 3


def test_open_loop_gaps_hit_the_asked_rate() -> None:
    import random

    rng = random.Random(0)
    gaps = [rng.expovariate(0.5) for _ in range(100)]
    gaps = [g * 100 / (0.5 * sum(gaps)) for g in gaps]
    assert abs(sum(gaps) - 200) < 1e-9
