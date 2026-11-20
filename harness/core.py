"""The part that is the same on every machine: types, the three ports, the trial loop."""

import random
import statistics
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import AbstractContextManager
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Protocol, assert_never


class Scope(StrEnum):
    GPU = "gpu"
    SOC = "cpu+gpu+dram"
    CPU_DRAM = "cpu+dram"
    BOARD = "board"


@dataclass(frozen=True, slots=True)
class Measured:
    joules: float
    scope: Scope


@dataclass(frozen=True, slots=True)
class NotMeasurable:
    reason: str


type Reading = Measured | NotMeasurable


class Meter(Protocol):
    name: str

    def measure[T](self, work: Callable[[], T]) -> tuple[T, Reading]: ...


@dataclass(frozen=True, slots=True)
class Raw:
    text: str


@dataclass(frozen=True, slots=True)
class Chat:
    text: str


type Prompt = Raw | Chat


@dataclass(frozen=True, slots=True)
class UpTo:
    tokens: int


@dataclass(frozen=True, slots=True)
class Exactly:
    tokens: int


type Budget = UpTo | Exactly


@dataclass(frozen=True, slots=True, kw_only=True)
class Completion:
    prompt_tokens: int
    output_tokens: int
    ttft_s: float
    total_s: float


class Session(Protocol):
    def generate(self, prompt: Prompt, budget: Budget) -> Completion: ...


class Engine(Protocol):
    name: str

    def serve(self, model: Path, ctx: int, slots: int) -> AbstractContextManager[Session]: ...


class Machine(Protocol):
    name: str

    def meter(self) -> AbstractContextManager[Meter]: ...

    def state(self) -> dict[str, str]: ...


@dataclass(frozen=True, slots=True, kw_only=True)
class Repeat:
    prompts: tuple[Prompt, ...]
    parallel: int


@dataclass(frozen=True, slots=True, kw_only=True)
class EachPrompt:
    prompts: tuple[Prompt, ...]


@dataclass(frozen=True, slots=True, kw_only=True)
class Pool:
    prompts: tuple[Prompt, ...]
    clients: int

    def __post_init__(self) -> None:
        if self.clients < 1 or not self.prompts:
            raise ValueError("a pool needs at least one client and one prompt")


@dataclass(frozen=True, slots=True, kw_only=True)
class Open:
    prompts: tuple[Prompt, ...]
    rate: float
    slots: int
    seed: int = 0

    def __post_init__(self) -> None:
        if self.rate <= 0 or self.slots < 1 or not self.prompts:
            raise ValueError("open loop needs a positive rate, at least one slot and one prompt")


@dataclass(frozen=True, slots=True, kw_only=True)
class Workload:
    name: str
    shape: Repeat | EachPrompt | Pool | Open
    budget: Budget
    ctx: int


@dataclass(frozen=True, slots=True, kw_only=True)
class IdleWatts:
    mean: float
    sd: float


type Idle = IdleWatts | NotMeasurable


@dataclass(frozen=True, slots=True, kw_only=True)
class Joules:
    raw: float
    idle: float
    scope: Scope

    @property
    def net(self) -> float:
        return self.raw - self.idle


type Energy = Joules | NotMeasurable


@dataclass(frozen=True, slots=True, kw_only=True)
class Trial:
    wall_s: float
    energy: Energy
    done: tuple[Completion, ...]

    @property
    def tokens(self) -> int:
        return sum(c.output_tokens for c in self.done)


def idle_baseline(meter: Meter, n: int = 5, window_s: float = 1.0) -> Idle:
    watts: list[float] = []
    for _ in range(n):
        t0 = time.perf_counter()
        _, reading = meter.measure(lambda: time.sleep(window_s))
        match reading:
            case Measured(joules=j):
                watts.append(j / (time.perf_counter() - t0))
            case NotMeasurable():
                return reading
            case _ as unreachable:
                assert_never(unreachable)
    return IdleWatts(mean=statistics.mean(watts), sd=statistics.stdev(watts))


def net_of(reading: Reading, idle: Idle, wall_s: float) -> Energy:
    match reading:
        case NotMeasurable():
            return reading
        case Measured(joules=j, scope=scope):
            match idle:
                case NotMeasurable():
                    return idle
                case IdleWatts(mean=w):
                    return Joules(raw=j, idle=w * wall_s, scope=scope)
                case _ as unreachable:
                    assert_never(unreachable)
        case _ as unreachable:
            assert_never(unreachable)


def run_trial(
    session: Session, meter: Meter, idle: Idle, prompts: tuple[Prompt, ...], parallel: int, budget: Budget
) -> Trial:
    def one(prompt: Prompt) -> Completion:
        return session.generate(prompt, budget)

    def send() -> tuple[Completion, ...]:
        with ThreadPoolExecutor(parallel) as pool:
            return tuple(pool.map(one, prompts))

    t0 = time.perf_counter()
    done, reading = meter.measure(send)
    wall_s = time.perf_counter() - t0
    return Trial(wall_s=wall_s, energy=net_of(reading, idle, wall_s), done=done)


def run_open(
    session: Session, meter: Meter, idle: Idle, prompts: tuple[Prompt, ...], gaps: list[float], budget: Budget
) -> Trial:
    # requests go out on the poisson schedule even if the server is behind, so latency includes its queue
    def send() -> tuple[Completion, ...]:
        with ThreadPoolExecutor(len(prompts)) as pool:
            jobs = []
            due = time.perf_counter()
            for prompt, gap in zip(prompts, gaps, strict=True):
                due += gap
                time.sleep(max(0.0, due - time.perf_counter()))
                jobs.append(pool.submit(session.generate, prompt, budget))
            return tuple(j.result() for j in jobs)

    t0 = time.perf_counter()
    done, reading = meter.measure(send)
    wall_s = time.perf_counter() - t0
    return Trial(wall_s=wall_s, energy=net_of(reading, idle, wall_s), done=done)


def _pct(xs: list[float], q: int) -> float:
    return statistics.quantiles(xs, n=100, method="inclusive")[q - 1]


def _pm(xs: list[float]) -> str:
    if len(xs) < 2:
        return f"{xs[0]:.3f}"
    return f"{statistics.mean(xs):.3f} +/- {statistics.stdev(xs):.3f}"


def _trial_line(t: Trial) -> str:
    ttft_ms = statistics.mean(c.ttft_s for c in t.done) * 1000
    prompt_tok = sum(c.prompt_tokens for c in t.done)
    speed = f"in={prompt_tok} tok={t.tokens} ttft={ttft_ms:.0f}ms tok/s={t.tokens / t.wall_s:.1f}"
    if len(t.done) > 1:
        lat = [c.total_s * 1000 for c in t.done]
        first = [c.ttft_s * 1000 for c in t.done]
        speed += (
            f" ttft_p90={_pct(first, 90):.0f}ms lat_p50={_pct(lat, 50):.0f}ms lat_p90={_pct(lat, 90):.0f}ms"
            f" req/s={len(t.done) / t.wall_s:.3f}"
        )
    match t.energy:
        case Joules() as e:
            per_tok = f"{e.net / t.tokens:.4f}" if t.tokens else "n/a"
            return (
                f"wall={t.wall_s:.2f}s J_raw={e.raw:.2f} J_idle={e.idle:.2f} J_net={e.net:.2f} "
                f"{speed} J/tok_net={per_tok}"
            )
        case NotMeasurable():
            return f"wall={t.wall_s:.2f}s energy=n/a {speed}"
        case _ as unreachable:
            assert_never(unreachable)


def _summary(trials: list[Trial]) -> list[str]:
    out = [
        f"wall:        {_pm([t.wall_s for t in trials])} s",
        f"ttft:        {_pm([statistics.mean(c.ttft_s for c in t.done) * 1000 for t in trials])} ms",
        f"tok/s:       {_pm([t.tokens / t.wall_s for t in trials])}",
    ]
    joules = [(t.energy, t.tokens) for t in trials if isinstance(t.energy, Joules)]
    if len(joules) < len(trials):
        reasons = {t.energy.reason for t in trials if isinstance(t.energy, NotMeasurable)}
        return [*out, f"energy:      not measurable ({'; '.join(sorted(reasons))})"]
    with_tokens = [(e, n) for e, n in joules if n]
    tokens = sum(n for _, n in joules)
    net = sum(e.net for e, _ in joules)
    return [
        *out,
        f"energy_raw:  {_pm([e.raw for e, _ in joules])} J  ({joules[0][0].scope} power)",
        f"energy_net:  {_pm([e.net for e, _ in joules])} J  (idle subtracted)",
        f"J/tok (raw): {_pm([e.raw / n for e, n in with_tokens])}",
        f"J/tok (net): {_pm([e.net / n for e, n in with_tokens])}",
        f"total:       {tokens} tokens out, {net:.1f} J net, {net / tokens:.4f} J/tok overall",
    ]


def describe(machine: Machine) -> None:
    print(f"machine: {machine.name}")
    for key, value in machine.state().items():
        print(f"  {key}: {value}")


def show_idle(idle: Idle) -> None:
    match idle:
        case IdleWatts(mean=mean, sd=sd):
            print(f"idle baseline: {mean:.3f} W (sd {sd:.3f} W, 5 x 1s)")
        case NotMeasurable(reason=reason):
            print(f"idle baseline: not measurable ({reason})")
        case _ as unreachable:
            assert_never(unreachable)


def _budget(b: Budget) -> str:
    match b:
        case UpTo(tokens=n):
            return f"max_tokens={n}"
        case Exactly(tokens=n):
            return f"exactly {n} tokens (eos ignored)"
        case _ as unreachable:
            assert_never(unreachable)


def run(
    machine: Machine, engine: Engine, model: Path, work: Workload, *, trials: int, warmup: int
) -> list[Trial]:
    gaps: list[float] = []
    match work.shape:
        case Repeat(prompts=prompts, parallel=parallel):
            plan = [prompts] * (warmup + trials)
            shape = f"the same {len(prompts)} prompt(s) every trial, {parallel} at a time"
        case EachPrompt(prompts=prompts):
            parallel = 1
            plan = [prompts[:1]] * warmup + [(p,) for p in prompts]
            shape = f"each of {len(prompts)} prompts once, one at a time"
        case Pool(prompts=prompts, clients=clients):
            parallel = clients
            plan = [prompts[:clients]] * warmup + [prompts]
            shape = f"all {len(prompts)} prompts in one run, {clients} at a time"
        case Open(prompts=prompts, rate=rate, slots=slots, seed=seed):
            parallel = slots
            plan = [prompts[:slots]] * warmup + [prompts]
            rng = random.Random(seed)
            gaps = [rng.expovariate(rate) for _ in prompts]
            # rescale so the gaps add up to exactly n / rate, otherwise one seed can be 20% off the asked rate
            gaps = [g * len(prompts) / (rate * sum(gaps)) for g in gaps]
            shape = f"{len(prompts)} prompts arriving at {rate:g} req/s (poisson, seed {seed}), {slots} slots"
        case _ as unreachable:
            assert_never(unreachable)

    with machine.meter() as meter:
        print(f"backend: {meter.name}")
        describe(machine)
        print(f"engine: {engine.name}")
        print(f"model: {model.name}")
        print(f"workload: {work.name}  {shape}, {_budget(work.budget)} ctx={work.ctx}")
        print(f"trials: {warmup} warmup + {len(plan) - warmup} measured\n")

        idle = idle_baseline(meter)
        show_idle(idle)

        measured: list[Trial] = []
        with engine.serve(model, work.ctx, parallel) as session:
            for i, prompts in enumerate(plan):
                if gaps and i >= warmup:
                    t = run_open(session, meter, idle, prompts, gaps, work.budget)
                else:
                    t = run_trial(session, meter, idle, prompts, parallel, work.budget)
                if i < warmup:
                    print(f"  trial {i + 1}/{len(plan)} (warmup ) {_trial_line(t)} [discarded]")
                else:
                    measured.append(t)
                    print(f"  trial {i + 1}/{len(plan)} (measure) {_trial_line(t)}")

    print(f"\n  --- summary, n={len(measured)} ---")
    for line in _summary(measured):
        print(f"  {line}")
    return measured
