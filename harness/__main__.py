"""proxyadapt: measure LLM inference energy the same way on every machine.

proxyadapt check                         what this machine can measure
proxyadapt idle                          idle power
proxyadapt run --model x.gguf            run a workload and print the trials
"""

import argparse
import shutil
import subprocess
import time
from pathlib import Path
from typing import assert_never

from harness.core import Machine, Measured, NotMeasurable, describe, idle_baseline, run, show_idle
from harness.engines import LlamaServer
from harness.machines import MACHINES, detect
from harness.workloads import WORKLOADS, workload


def _machine(name: str) -> Machine:
    if name != "auto":
        return MACHINES[name]
    found = detect()
    if found is None:
        raise SystemExit(f"could not tell which machine this is, pass --machine {sorted(MACHINES)}")
    return MACHINES[found]


def check(machine: Machine, server: Path, model_dir: Path) -> None:
    describe(machine)
    with machine.meter() as meter:
        t0 = time.perf_counter()
        _, reading = meter.measure(lambda: time.sleep(1))
        match reading:
            case Measured(joules=j, scope=scope):
                watts = j / (time.perf_counter() - t0)
                print(f"energy: {meter.name}, covers {scope}, {watts:.2f} W right now")
            case NotMeasurable(reason=reason):
                print(f"energy: not measurable ({reason})")
            case _ as unreachable:
                assert_never(unreachable)
    if server.exists():
        out = subprocess.run([str(server), "--version"], capture_output=True, text=True)
        version = next((ln for ln in (out.stdout + out.stderr).splitlines() if "version" in ln), "")
        print(f"engine: llama.cpp at {server} ({version.strip() or 'version unknown'})")
    else:
        print(f"engine: no llama-server at {server}")
    models = sorted(model_dir.glob("*.gguf"))
    print(f"models: {len(models)} in {model_dir}")
    for m in models:
        print(f"  {m.name}  {m.stat().st_size / 2**30:.2f} GiB")


def main() -> None:
    found = shutil.which("llama-server") or str(Path.home() / "llama.cpp/build/bin/llama-server")
    ap = argparse.ArgumentParser(prog="proxyadapt", description=__doc__.split("\n")[0])
    ap.add_argument("--machine", default="auto", choices=["auto", *sorted(MACHINES)])
    ap.add_argument("--server", type=Path, default=Path(found), help="path to llama-server")
    sub = ap.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("check", help="what this machine can measure")
    c.add_argument("--models", type=Path, default=Path.home() / "models")

    sub.add_parser("idle", help="idle power")

    r = sub.add_parser("run", help="run a workload and print the trials")
    r.add_argument("--model", required=True, type=Path)
    r.add_argument(
        "--workload", default="single", help=f"one of {sorted(WORKLOADS)} or ifeval<n>-rate<r>-np<slots>"
    )
    r.add_argument("--gpu-layers", type=int, default=99)
    r.add_argument("--trials", type=int, default=10)
    r.add_argument("--warmup", type=int, default=1)

    args = ap.parse_args()
    machine = _machine(args.machine)
    server: Path = args.server.expanduser()

    if args.cmd == "check":
        check(machine, server, args.models.expanduser())
    elif args.cmd == "idle":
        describe(machine)
        with machine.meter() as meter:
            show_idle(idle_baseline(meter))
    else:
        run(
            machine,
            LlamaServer(server, args.gpu_layers),
            args.model.expanduser(),
            workload(args.workload),
            trials=args.trials,
            warmup=args.warmup,
        )


if __name__ == "__main__":
    main()
