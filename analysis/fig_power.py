"""Net power against speed for every knob setting, one request at a time. Energy per token is the slope from the origin.
usage: uv run --with matplotlib python analysis/fig_power.py   (reads decode.csv, writes power_speed.png)
"""
import csv

import numpy as np
from matplotlib.lines import Line2D

import common as cm

rows = list(csv.DictReader(open(cm.OUT / "decode.csv")))
d = {(r["machine"], r["model"], r["level"]): r for r in rows}
RAYS = {"orin-nano": [0.1, 0.2, 0.4, 0.8], "apple-m4": [0.05, 0.1, 0.2, 0.4, 0.8], "rtx8000": [0.5, 1, 2, 4]}


def f(r, k):
    return float(r[k])


def rays(ax, vals, xmax, ymax):
    for v in vals:
        ax.plot([0, xmax], [0, v * xmax], color="#C8C8C8", lw=0.8, ls=":", zorder=0)
        if v * xmax <= ymax:
            ax.text(xmax * 0.985, v * xmax, f"{v:g} J/token", ha="right", va="bottom", fontsize=7.5, color="#777777")
        else:
            ax.text(ymax / v, ymax * 0.985, f"{v:g} J/token", ha="right", va="top", fontsize=7.5, color="#777777", rotation=0)


def panel(ax, machine, levels, caps=()):
    xs, ys = [], []
    for key, label in cm.MODELS:
        pts = [d[(machine, label, kl)] for kl in levels]
        x = [f(r, "agg_tps") for r in pts]
        y = [f(r, "power_net") for r in pts]
        ax.errorbar(x, y, xerr=[f(r, "agg_tps_ci95") for r in pts], yerr=[f(r, "power_net_ci95") for r in pts],
                    capsize=1.5, elinewidth=0.8, **cm.line_style(key))
        allp = pts + [d[(machine, label, kl)] for kl in caps]
        for kl in caps:
            r = d[(machine, label, kl)]
            st = cm.line_style(key)
            ax.plot(f(r, "agg_tps"), f(r, "power_net"), marker=st["marker"], ms=7, mfc="white", mec=st["color"], mew=1.4, ls="none", zorder=4)
        best = min(allp, key=lambda r: f(r, "net_jt"))
        ax.plot(f(best, "agg_tps"), f(best, "power_net"), marker="*", ms=13, color=cm.INK, ls="none", zorder=5)
        xs += [f(r, "agg_tps") for r in allp]
        ys += [f(r, "power_net") for r in allp]
    xmax, ymax = max(xs) * 1.12, max(ys) * 1.18
    ax.set_xlim(0, xmax)
    ax.set_ylim(0, ymax)
    rays(ax, RAYS[machine], xmax, ymax)
    ax.grid(axis="x", color="#F0F0F0", linewidth=0.5)


fig, axes = cm.plt.subplots(1, 3, figsize=(14, 5.8))
for ax, machine in zip(axes, cm.MACHINES):
    if machine == "rtx8000":
        panel(ax, machine, [f"{c} MHz" for c in cm.CLOCKS], caps=["100 W", "150 W", "200 W", "260 W"])
        sub = "pinned clocks 300 to 2100 MHz (line), power limits (hollow)"
    else:
        panel(ax, machine, [kl for _, kl in cm.KNOBS[machine]])
        sub = " -> ".join(kl for _, kl in cm.KNOBS[machine])
    cm.style(ax, "Speed (tokens / s over request time)", "Net power (W)")
    ax.set_title(f"{cm.MACHINES[machine]}\n{sub}", loc="left", fontsize=10, linespacing=1.4)

idle = {m: [f(r, "idle_w") for r in rows if r["machine"] == m] for m in cm.MACHINES}
handles = [Line2D([], [], label=label, **cm.line_style(key)) for key, label in cm.MODELS]
handles.append(Line2D([], [], marker="*", ms=12, color=cm.INK, ls="none", label="lowest energy per token (net of idle)"))
leg = fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.05, 0.895), ncol=6, fontsize=9, columnspacing=1.4)
cm.title(fig, "Power against speed: energy per token is the slope of the line from the origin",
         "One request at a time, 541 IFEval prompts, mean of 5 passes; error bars are 95% CI across passes (both axes).")
cm.caption(fig, "Net power = average power while answering minus the idle baseline ("
           + ", ".join(f"{cm.MACHINES[m]} {min(v):.1f} to {max(v):.1f} W" for m, v in idle.items())
           + "). Speed = all tokens / all request time, so energy per token (net of idle) = net power / speed exactly.\n"
           "Dotted grey lines are constant energy per token (net of idle). Points along each line follow the knob from its lowest to its highest setting. "
           "n = 5 passes per point (4 for Llama 3.2 1B at 1050 MHz).")
fig.subplots_adjust(left=0.05, right=0.99, top=0.74, bottom=0.17, wspace=0.22)
cm.legend_clear(fig, leg, axes)
cm.save(fig, "power_speed.png")

for m in cm.MACHINES:
    print(f"{cm.MACHINES[m]}: idle baseline {min(idle[m]):.1f} to {max(idle[m]):.1f} W")
