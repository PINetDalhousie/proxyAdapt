"""Counts the passes behind every configuration the thesis uses and flags any with fewer than 5.
usage: uv run --with matplotlib python analysis/passes.py   (writes figures/thesis/passes.csv)
"""
import csv
import re

import common as cm

CONC = {"rtx8000": [2, 4, 8, 16, 32, 64, 128], "orin-nano": [2, 4, 8, 16], "apple-m4": [2, 4, 8]}
OPEN = {"orin-nano": "pm-25w", "rtx8000": "clk-default-soc", "apple-m4": "pm-high"}
OPEN_MODELS = ["Llama-3.2-1B-Instruct-Q4_K_M", "qwen2.5-3b-instruct-q4_k_m"]


def dropped(machine, model, knob, clients=1):
    d = cm.exp_dir(machine, clients)
    return sum(1 for e in cm.EXCLUDE if e.startswith(f"{machine}/{d.name}/{model}__{knob}"))


def check(ps):
    return sum(p["path"].read_text().count("(measure)") - p["trials"] for p in ps)


rows = []
for machine, knobs in cm.KNOBS.items():
    for key, _ in cm.MODELS:
        for k, kl in knobs:
            ps = cm.runs(machine, key, k)
            rows.append(["knob", machine, cm.LABEL[key], kl, len(ps), dropped(machine, key, k), check(ps)])
for key, _ in cm.MODELS:
    for c in cm.CLOCKS:
        ps = cm.runs("rtx8000", key, f"clk-{c}")
        rows.append(["clock", "rtx8000", cm.LABEL[key], f"{c} MHz", len(ps), dropped("rtx8000", key, f"clk-{c}"), check(ps)])
for machine, cs in CONC.items():
    k = cm.DEFAULT_KNOB[machine]
    for key, _ in cm.MODELS:
        for c in cs:
            ps = cm.runs(machine, key, k, c)
            rows.append(["users", machine, cm.LABEL[key], f"{c} users", len(ps), dropped(machine, key, k, c), check(ps)])
for key, _ in cm.MODELS:
    for k in ("pl-100", "pl-150", "pl-200"):
        ps = cm.runs("rtx8000", key, k, 16)
        rows.append(["limit 16 users", "rtx8000", cm.LABEL[key], f"{k[3:]} W, 16 users", len(ps), dropped("rtx8000", key, k, 16), check(ps)])
for machine, k in OPEN.items():
    d = cm.DATA / machine / "llamacpp_ifeval541-open"
    for key in OPEN_MODELS:
        pat = re.compile(rf"{re.escape(key)}__{k}(?:-r\d+)?-rate([\d.]+)__n1\.log$")
        by = {}
        for p in sorted(d.glob("*__n1.log")):
            if m := pat.match(p.name):
                by.setdefault(m[1], []).append(cm.pass_stats(p))
        for r, ps in sorted(by.items(), key=lambda x: float(x[0])):
            rows.append(["open loop", machine, cm.LABEL[key], f"{r} req/s", len(ps), 0, check(ps)])

with open(cm.OUT / "passes.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["experiment", "machine", "model", "level", "passes", "dropped", "trials_without_energy"])
    w.writerows(rows)

total = {}
for r in rows:
    total.setdefault(r[0], [0, 0])
    total[r[0]][0] += 1
    total[r[0]][1] += r[4]
for e, (n, p) in total.items():
    print(f"{e:10} {n:4} configurations, {p:5} passes")
print(f"all        {len(rows):4} configurations, {sum(r[4] for r in rows):5} passes")
short = [r for r in rows if r[4] < 5]
print(f"fewer than 5 passes: {len(short)}")
for r in short:
    print("  ", r)
odd = [r for r in rows if r[4] > 5 or r[6]]
print(f"more than 5 passes, or trials with no energy reading (left out of every mean): {len(odd)}")
for r in odd:
    print("  ", r)
