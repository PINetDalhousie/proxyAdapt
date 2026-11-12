"""Energy per token and speed at each gpu clock, from the full ifeval logs.

usage: clock_sweep.py <machine> <gpu|soc>
gpu reads the gpu-only logs (clk-1800, clk-1800-r2, ...), soc reads the cpu+gpu+dram logs (clk-1800-soc1, ...).
Passes of one clock are averaged. J/tok is joules over the measured trials divided by their tokens.
"""

import re
import statistics
import sys
from pathlib import Path

DATA = Path(__file__).resolve().parent.parent / "data"
TRIAL = re.compile(r"\(measure\).*?tok=(\d+).*?tok/s=([\d.]+)")
JOULES = re.compile(r"J_raw=(-?[\d.]+) J_idle=(-?[\d.]+) J_net=(-?[\d.]+)")

machine, scope = sys.argv[1:3]
extra = r"-soc\d+" if scope == "soc" else r"(?:-r\d+)?"
name = re.compile(rf"(?P<model>.+)__clk-(?P<clk>default|\d+){extra}__n541\.log$")


def read(path: Path) -> tuple[float, float, float]:
    raw = net = 0.0
    tok = 0
    speeds = []
    for line in path.read_text().splitlines():
        t = TRIAL.search(line)
        if not t:
            continue
        speeds.append(float(t[2]))
        if j := JOULES.search(line):
            raw += float(j[1])
            net += float(j[3])
            tok += int(t[1])
    return net / tok, raw / tok, statistics.mean(speeds)


cells: dict[tuple[str, str], list[tuple[float, float, float]]] = {}
for p in (DATA / machine / "llamacpp_ifeval").glob("*__n541.log"):
    if m := name.match(p.name):
        cells.setdefault((m["model"], m["clk"]), []).append(read(p))

clocks = sorted({c for _, c in cells if c != "default"}, key=int, reverse=True)
cols = ["default", *clocks]
print("net J/tok / raw J/tok (tok/s) xpasses")
print("model," + ",".join(cols))
for model in sorted({m for m, _ in cells}):
    row = []
    for c in cols:
        v = cells.get((model, c))
        if not v:
            row.append("")
            continue
        net, raw, speed = (statistics.mean(x[i] for x in v) for i in range(3))
        row.append(f"{net:.3f} / {raw:.3f} ({speed:.0f}) x{len(v)}")
    print(f"{model[:20]}," + ",".join(row))

print()
for model in sorted({m for m, _ in cells}):
    got = {c: tuple(statistics.mean(x[i] for x in cells[(model, c)]) for i in range(3)) for c in clocks if (model, c) in cells}
    if "2100" not in got:
        continue
    best = min(got, key=lambda c: got[c][0])
    net, raw, speed = got[best]
    n0, r0, s0 = got["2100"]
    print(f"{model[:20]}: lowest net J/tok at {best} MHz ({net:.3f}); against 2100 MHz net {100 * (net / n0 - 1):+.0f}%, raw {100 * (raw / r0 - 1):+.0f}%, speed {100 * (speed / s0 - 1):+.0f}%")
