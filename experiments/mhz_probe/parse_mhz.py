"""Summarise mean steady-state MHz per cluster from the captured powermetrics logs."""
import re, statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent
PATTERNS = {
    "E-cluster":  re.compile(r"^E-Cluster HW active frequency: (\d+) MHz"),
    "P0-cluster": re.compile(r"^P0-Cluster HW active frequency: (\d+) MHz"),
    "P1-cluster": re.compile(r"^P1-Cluster HW active frequency: (\d+) MHz"),
    "GPU":        re.compile(r"^GPU HW active frequency: (\d+) MHz"),
}

def parse(path):
    out = {k: [] for k in PATTERNS}
    for line in path.read_text().splitlines():
        for name, pat in PATTERNS.items():
            m = pat.match(line)
            if m:
                out[name].append(int(m.group(1)))
    return out

print(f"{'mode':<6} {'E-cluster':>10} {'P0-cluster':>11} {'P1-cluster':>11} {'GPU':>8}")
for tag in ("auto", "lpm", "high"):
    f = HERE / "logs" / f"mhz_{tag}.log"
    vals = parse(f)
    row = [tag]
    for name in ("E-cluster", "P0-cluster", "P1-cluster", "GPU"):
        v = vals[name]
        if v:
            row.append(f"{int(statistics.mean(v))}")
        else:
            row.append("-")
    print(f"{row[0]:<6} {row[1]:>10} {row[2]:>11} {row[3]:>11} {row[4]:>8}")
