"""Net and raw J/tok and speed per setting for full-IFEval logs, one column per knob label.

usage: knob_table.py <machine> <label> [<label> ...]
A label is the knob in the log name without the -rN pass suffix (pm-25w, pm-15w, ...);
repeat passes of one label are averaged. J/tok = joules over the measured trials divided
by their tokens; net has the idle baseline subtracted, raw does not.
"""
import re
import statistics
import sys
from pathlib import Path

DATA = Path(__file__).resolve().parent.parent / "data"
NAME = re.compile(r"(?P<model>.+)__(?P<knob>.+?)(?:-r\d+)?__n541\.log$")
TRIAL = re.compile(r"\(measure\).*?tok=(\d+).*?tok/s=([\d.]+)")
JOULES = re.compile(r"J_raw=(-?[\d.]+) J_idle=(-?[\d.]+) J_net=(-?[\d.]+)")


def read(path: Path) -> tuple[float, float, float]:
    raw = net = 0.0
    tok = 0
    speeds = []
    for line in path.read_text().splitlines():
        t = TRIAL.search(line)
        if not t:
            continue
        speeds.append(float(t[2]))
        if (j := JOULES.search(line)):
            raw += float(j[1])
            net += float(j[3])
            tok += int(t[1])
    return net / tok, raw / tok, statistics.mean(speeds)


machine, labels = sys.argv[1], sys.argv[2:]
cells: dict[tuple[str, str], list[tuple[float, float, float]]] = {}
for p in (DATA / machine / "llamacpp_ifeval").glob("*__n541.log"):
    m = NAME.match(p.name)
    if m and m["knob"] in labels:
        cells.setdefault((m["model"], m["knob"]), []).append(read(p))

print("model," + ",".join(f"{lab} net / raw J/tok (tok/s)" for lab in labels))
for model in sorted({m for m, _ in cells}):
    row = []
    for lab in labels:
        v = cells.get((model, lab))
        row.append("" if not v else "{:.3f} / {:.3f} ({:.0f})".format(*(statistics.mean(x[i] for x in v) for i in range(3))))
    print(f"{model[:20]}," + ",".join(row))
