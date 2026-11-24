"""Energy and speed against the number of clients, from the ifeval-c2 to c32 pool logs.

usage: concurrency.py [--drop=<dir/log name> ...] <machine> <knob> [<one-at-a-time knob>]
--drop leaves one log out (e.g. llamacpp_ifeval-c2/<log>), such as a pass whose idle baseline was not idle.
The third argument adds a c=1 row from the full IFEval logs with that label (e.g. clk-default-soc
on rtx8000, whose passes are soc1 to soc5). Each value is the mean over passes, +- the 95%
confidence interval across passes (t distribution). Latency is per request. tok/s is the whole
pool's throughput for c>1 and the mean per-request speed for c=1.
"""
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path

DATA = Path(__file__).resolve().parent.parent / "data"
T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262}
TRIAL = re.compile(
    r"\(measure\).*?J_raw=(-?[\d.]+) J_idle=(-?[\d.]+) J_net=(-?[\d.]+).*?tok=(\d+) ttft=([\d.]+)ms"
    r" tok/s=([\d.]+)(?:.*?lat_p50=([\d.]+)ms lat_p90=([\d.]+)ms)?"
)
COLS = ["J_tok_net", "J_tok_raw", "tok_s", "ttft_ms", "lat_p50_ms", "lat_p90_ms"]


def read(path):
    raw = net = tok = 0.0
    tt, ts, l50, l90 = [], [], [], []
    for line in path.read_text().splitlines():
        if not (m := TRIAL.search(line)):
            continue
        raw += float(m[1])
        net += float(m[3])
        tok += int(m[4])
        tt.append(float(m[5]))
        ts.append(float(m[6]))
        if m[7]:
            l50.append(float(m[7]))
            l90.append(float(m[8]))
    if not tok:
        return None
    nan = float("nan")
    return [net / tok, raw / tok, statistics.mean(ts), statistics.mean(tt),
            statistics.mean(l50) if l50 else nan, statistics.mean(l90) if l90 else nan]


def ci(xs):
    xs = [x for x in xs if x == x]
    if len(xs) < 2:
        return (xs[0] if xs else float("nan")), float("nan")
    return statistics.mean(xs), T95[len(xs) - 1] * statistics.stdev(xs) / len(xs) ** 0.5


drop = {a.removeprefix("--drop=") for a in sys.argv[1:] if a.startswith("--drop=")}
args = [a for a in sys.argv[1:] if not a.startswith("--")]
machine, knob = args[0], args[1]
base = args[2] if len(args) > 2 else None
rows = defaultdict(list)
for c in (2, 4, 8, 16, 32, 64, 128):
    pat = re.compile(rf"(.+)__{re.escape(knob)}(?:-r\d+)?__n1\.log$")
    for path in sorted((DATA / machine / f"llamacpp_ifeval-c{c}").glob("*__n1.log")):
        if f"{path.parent.name}/{path.name}" not in drop and (m := pat.match(path.name)) and (v := read(path)):
            rows[(m[1], c)].append(v)
if base:
    pat = re.compile(rf"(.+)__{re.escape(base)}(?:\d+|-r\d+)?__n541\.log$")
    for path in sorted((DATA / machine / "llamacpp_ifeval").glob("*__n541.log")):
        if f"{path.parent.name}/{path.name}" not in drop and (m := pat.match(path.name)) and (v := read(path)):
            rows[(m[1], 1)].append(v)

print("machine,model,clients,passes," + ",".join(f"{c},{c}_ci95" for c in COLS))
for (model, c), passes in sorted(rows.items()):
    cells = []
    for i in range(len(COLS)):
        mu, h = ci([p[i] for p in passes])
        cells += [f"{mu:.4g}", f"{h:.2g}"]
    print(f"{machine},{model[:22]},{c},{len(passes)}," + ",".join(cells))
