"""Net power against speed for every knob setting, one request at a time. Energy per token is the slope from the origin.
usage: uv run --with matplotlib python analysis/fig_power.py   (reads decode.csv, writes power_speed.png)
"""
import csv

import common as cm

rows = list(csv.DictReader(open(cm.OUT / "decode.csv")))
d = {(r["machine"], r["model"], r["level"]): r for r in rows}
RAYS = {"orin-nano": [0.1, 0.2, 0.4, 0.8], "apple-m4": [0.05, 0.1, 0.2, 0.4, 0.8], "rtx8000": [0.5, 1, 2, 4]}


def f(r, k):
    return float(r[k])


def rays(ax, vals, curves):
    fig = ax.figure
    xmax, ymax = ax.get_xlim()[1], ax.get_ylim()[1]
    dots = []
    for x, y in curves:
        for a in range(len(x) - 1):
            dots += [(x[a] + (x[a + 1] - x[a]) * t / 12, y[a] + (y[a + 1] - y[a]) * t / 12) for t in range(13)]
    dots = ax.transData.transform(dots)
    area = ax.get_window_extent()
    placed = []
    for v in vals:
        ex, ey = (xmax, v * xmax) if v * xmax <= ymax else (ymax / v, ymax)
        side = ex == xmax
        spots = [dict(ha="right", va="bottom", xytext=(-2, 2)), dict(ha="right", va="top", xytext=(-2, -2))] if side else [
            dict(ha="center", va="top", xytext=(0, -3)), dict(ha="right", va="top", xytext=(-3, -3)), dict(ha="left", va="top", xytext=(3, -3))]
        for sp in spots:
            t = ax.annotate(f"{v:g} J/token", (ex, ey), textcoords="offset points", fontsize=8, color="#777777", **sp)
            fig.canvas.draw()
            bb = t.get_window_extent()
            clear = (area.x0 - 2 <= bb.x0 and bb.x1 <= area.x1 + 2 and area.y0 - 2 <= bb.y0 and bb.y1 <= area.y1 + 2
                     and not any(bb.x0 <= px <= bb.x1 and bb.y0 <= py <= bb.y1 for px, py in dots)
                     and not any(bb.overlaps(o) for o in placed))
            if clear:
                placed.append(bb)
                ax.plot([0, xmax], [0, v * xmax], color="#C8C8C8", lw=0.8, ls=":", zorder=0)
                break
            t.remove()


def panel(ax, machine, levels, caps=()):
    xs, ys, curves = [], [], []
    for key, label in cm.MODELS:
        pts = [d[(machine, label, kl)] for kl in levels]
        x = [f(r, "agg_tps") for r in pts]
        y = [f(r, "power_net") for r in pts]
        st = cm.line_style(key)
        ax.errorbar(x, y, xerr=[f(r, "agg_tps_ci95") for r in pts], yerr=[f(r, "power_net_ci95") for r in pts],
                    capsize=1.2, elinewidth=0.6, **{**st, "ms": 3.4 if machine == "rtx8000" else st["ms"]})
        allp = pts + [d[(machine, label, kl)] for kl in caps]
        for kl in caps:
            r = d[(machine, label, kl)]
            ax.plot(f(r, "agg_tps"), f(r, "power_net"), marker=st["marker"], ms=5, mfc="white", mec=st["color"], mew=1.1, ls="none", zorder=4)
        best = min(allp, key=lambda r: f(r, "net_jt"))
        ax.plot(f(best, "agg_tps"), f(best, "power_net"), marker="*", ms=10, color=cm.INK, ls="none", zorder=5)
        curves += [(x, y)] + [([f(r, "agg_tps")] * 2, [f(r, "power_net")] * 2) for r in allp]
        xs += [f(r, "agg_tps") for r in allp]
        ys += [f(r, "power_net") for r in allp]
    xmax, ymax = max(xs) * 1.12, max(ys) * 1.18
    ax.set_xlim(0, xmax)
    ax.set_ylim(0, ymax)
    ax.grid(axis="x", color="#F0F0F0", linewidth=0.5)
    return curves


fig, axes = cm.plt.subplots(1, 3, figsize=(cm.FIG_W, 2.8))
curves = {}
for ax, machine, letter in zip(axes, cm.MACHINES, "abc"):
    if machine == "rtx8000":
        curves[machine] = panel(ax, machine, [f"{c} MHz" for c in cm.CLOCKS], caps=["100 W", "150 W", "200 W", "260 W"])
    else:
        curves[machine] = panel(ax, machine, [kl for _, kl in cm.KNOBS[machine]])
    cm.style(ax, "Speed (tokens/s)", "Net power (W)" if letter == "a" else None)
    cm.panel_title(ax, letter, cm.MACHINES[machine])

leg = cm.shared_legend(fig, cm.model_handles(), 6)
fig.subplots_adjust(left=0.095, right=0.985, top=0.83, bottom=0.17, wspace=0.28)
for ax, machine in zip(axes, cm.MACHINES):
    rays(ax, RAYS[machine], curves[machine])
cm.legend_clear(fig, leg, list(axes))
cm.save(fig, "power_speed.png")

idle = {m: [f(r, "idle_w") for r in rows if r["machine"] == m] for m in cm.MACHINES}
for m in cm.MACHINES:
    print(f"{cm.MACHINES[m]}: idle baseline {min(idle[m]):.1f} to {max(idle[m]):.1f} W")
