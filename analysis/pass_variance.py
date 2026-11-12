"""Per-pass tokens, speed and energy for full-IFEval logs, read from the per-trial lines.

usage: pass_variance.py [--knob=<label>] [--drop=<label> ...] <machine> [<machine> ...]
--drop leaves a pass (e.g. pm-high-r2) out of the spread; it is still listed.
Pass 1 is the log whose knob has no -rN suffix; repeats are -r2, -r3, ...
J/tok is net joules over the measured trials divided by the tokens of those trials.
"""
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path

DATA = Path(__file__).resolve().parent.parent / "data"
NAME = re.compile(r"(?P<model>.+)__(?P<knob>.+?)(?:-r(?P<r>\d+))?__n541\.log$")
TRIAL = re.compile(r"\(measure\).*?tok=(\d+).*?tok/s=([\d.]+)")
NET = re.compile(r"J_raw=(-?[\d.]+) J_idle=(-?[\d.]+) J_net=(-?[\d.]+)")
IDLE = re.compile(r"idle baseline: ([\d.]+) W")

drop = {a.removeprefix("--drop=") for a in sys.argv[1:] if a.startswith("--drop=")}
only = next((a.removeprefix("--knob=") for a in sys.argv[1:] if a.startswith("--knob=")), "")
rows = defaultdict(list)
for machine in [a for a in sys.argv[1:] if not a.startswith("--")]:
    for path in sorted((DATA / machine / "llamacpp_ifeval").glob("*__n541.log")):
        m = NAME.match(path.name)
        if not m or (only and m["knob"] != only):
            continue
        tok = tok_ok = nm = 0
        net = raw = 0.0
        speeds = []
        idle = None
        for line in path.read_text().splitlines():
            if (i := IDLE.search(line)):
                idle = float(i[1])
            t = TRIAL.search(line)
            if not t:
                continue
            tok += int(t[1])
            speeds.append(float(t[2]))
            if (n := NET.search(line)):
                raw += float(n[1])
                net += float(n[3])
                tok_ok += int(t[1])
            else:
                nm += 1
        rows[(machine, m["model"])].append(
            (int(m["r"] or 1), m["knob"] + (f"-r{m['r']}" if m["r"] else ""), tok, nm, net / tok_ok if tok_ok else float("nan"), raw / tok_ok if tok_ok else float("nan"), statistics.mean(speeds), idle)
        )

print("machine,model,pass,tokens,not_measurable,J_per_tok_net,J_per_tok_raw,tok_per_s,idle_W")
for (machine, model), passes in sorted(rows.items()):
    for r, knob, tok, nm, jt, jr, ts, idle in sorted(passes):
        print(f"{machine},{model[:22]},{r},{tok},{nm},{jt:.4f},{jr:.4f},{ts:.1f},{idle}")
    if len(passes) > 1:
        js = [p[4] for p in passes if p[1] not in drop and p[4] == p[4]]
        spread = (max(js) - min(js)) / statistics.mean(js) * 100 if len(js) > 1 else float("nan")
        print(f"{machine},{model[:22]},SPREAD,{len({p[2] for p in passes})} distinct token totals,,{spread:.2f}% net J/tok over {len(js)} usable passes,,,")
