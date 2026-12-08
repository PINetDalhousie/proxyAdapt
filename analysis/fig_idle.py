"""Idle baseline: each machine at its baseline setting, and the RTX 8000 against the pinned clock.
Whiskers run from the lowest to the highest calibration (one per pass, five models, five passes).
usage: uv run --with matplotlib python analysis/fig_idle.py   (writes idle_power.csv and idle_power.png)
"""
import csv

from matplotlib.patches import Patch
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

import common as cm

SETTING = {"orin-nano": "25 W", "apple-m4": "High Power", "rtx8000": "260 W"}
SHORT = {"orin-nano": "Orin", "apple-m4": "Mac", "rtx8000": "RTX"}


def idle(machine, knob):
    return [p["idle_w"] for key, _ in cm.MODELS for p in cm.runs(machine, key, knob)]


def span(v):
    return sum(v) / len(v), min(v), max(v)


default = {m: idle(m, cm.DEFAULT_KNOB[m]) for m in cm.MACHINES}
pinned = {c: idle("rtx8000", f"clk-{c}") for c in cm.CLOCKS}

with open(cm.OUT / "idle_power.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["group", "level", "calibrations", "mean_w", "min_w", "max_w"])
    for m, v in default.items():
        w.writerow(["default setting", f"{cm.MACHINES[m]} {SETTING[m]}", len(v)] + [f"{x:.4g}" for x in span(v)])
    for c, v in pinned.items():
        w.writerow(["rtx pinned clock", f"{c} MHz", len(v)] + [f"{x:.4g}" for x in span(v)])

RTX = cm.MACHINE_COLOR["rtx8000"]
fig, (a, b) = cm.plt.subplots(1, 2, figsize=(cm.FIG_W, 2.8), gridspec_kw={"width_ratios": [1, 1.25]})
for x, m in enumerate(cm.MACHINES):
    mean, lo, hi = span(default[m])
    a.bar([x], [mean], 0.6, color=cm.MACHINE_COLOR[m], edgecolor=cm.INK, linewidth=0.35, yerr=[[mean - lo], [hi - mean]], capsize=1.5,
          error_kw={"elinewidth": 0.6, "ecolor": cm.INK, "capthick": 0.6})
    a.text(x + 0.38, mean, f"{mean:.1f}", ha="left", va="center", fontsize=8.5, color=cm.INK)
cm.style(a, "Machine and setting", "Idle power (W, log scale)")
a.set_yscale("log")
a.set_ylim(0.1, 100)
a.yaxis.set_major_locator(FixedLocator([0.1, 1, 10, 100]))
a.yaxis.set_minor_locator(NullLocator())
a.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
a.set_xticks(range(3))
a.set_xticklabels([f"{SHORT[m]}\n{SETTING[m]}".replace("High Power", "High") for m in cm.MACHINES])
a.set_xlim(-0.5, 2.9)
a.grid(axis="x", visible=False)
cm.panel_title(a, "a", "Baseline settings")

xs = cm.CLOCKS
stat = [span(pinned[c]) for c in xs]
b.errorbar(xs, [s[0] for s in stat], yerr=[[s[0] - s[1] for s in stat], [s[2] - s[0] for s in stat]], color=RTX, marker="o", ms=4, lw=1.2,
           capsize=1.5, elinewidth=0.6, ecolor=cm.INK)
for c, s in ((xs[0], stat[0]), (xs[-1], stat[-1])):
    b.text(c, s[2] + 1.5, f"{s[0]:.1f}", ha="center", va="bottom", fontsize=8.5, color=cm.INK)
d = span(default["rtx8000"])[0]
b.axhline(d, color=cm.INK, ls="--", lw=0.9)
b.text(2150, d - 1, "clock not pinned", ha="right", va="top", fontsize=8.5, color=cm.INK)
b.set_ylim(0, 65)
b.set_xticks([300, 600, 900, 1200, 1500, 1800, 2100])
b.set_xlim(200, 2200)
b.grid(axis="x", color="#F0F0F0", linewidth=0.5)
cm.style(b, "Pinned GPU clock (MHz)", "Idle power (W)")
cm.panel_title(b, "b", "RTX with the clock pinned")
leg = cm.shared_legend(fig, [Patch(facecolor=cm.MACHINE_COLOR[m], edgecolor=cm.INK, linewidth=0.35, label=cm.MACHINES[m]) for m in cm.MACHINES], 3)
cm.finish(fig, (a, b), leg, "idle_power.png", left=0.11, right=0.985, top=0.83, bottom=0.2, wspace=0.32)

for m in cm.MACHINES:
    print(f"{cm.MACHINES[m]} {SETTING[m]}: idle {span(default[m])[0]:.2f} W (min {span(default[m])[1]:.2f}, max {span(default[m])[2]:.2f}, n {len(default[m])})")
