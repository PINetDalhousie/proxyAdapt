"""Mac High Power against Automatic over time into a pass: average power and speed in time windows,
mean of the five models, 95% CI across passes. usage: uv run --with matplotlib python analysis/fig_mac_auto.py
(writes mac_auto_time.csv and mac_auto_time.png)
"""
import csv

import common as cm

MARKS = [60, 150, 300, 600]
EDGES = [0, 1, 2.5, 5, 10]
MODES = [("pm-high", "High Power", "#4D4D4D", "^"), ("pm-auto", "Automatic", "#1B9E77", "o")]


def windows(path):
    out, i, w, j, k, cum = [], 0, 0.0, 0.0, 0, 0.0
    for m in cm.TRIAL.finditer(path.read_text()):
        wall = float(m[1])
        cum += wall
        w += wall
        j += float(m[2])
        k += int(m[6])
        if cum >= MARKS[i]:
            out.append((j / w, k / w))
            w = j = 0.0
            k = 0
            i += 1
            if i == len(MARKS):
                return out
    if w:
        out.append((j / w, k / w))
    return out


def mode_stats(mode):
    per_model = [[windows(p["path"]) for p in cm.runs("apple-m4", key, mode)] for key, _ in cm.MODELS]
    assert all(len(m) == 5 and all(len(x) == 4 for x in m) for m in per_model), mode
    out = []
    for w in range(4):
        cell = {}
        for q, name in enumerate(("power", "tps")):
            passes = [{"v": sum(m[p][w][q] for m in per_model) / len(per_model)} for p in range(5)]
            cell[name] = cm.summ(passes, "v")
        out.append(cell)
    return out


stats = {mode: mode_stats(mode) for mode, *_ in MODES}

with open(cm.OUT / "mac_auto_time.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["mode", "window_start_min", "window_end_min", "passes", "power_w", "power_w_ci95", "tps", "tps_ci95"])
    for mode, label, *_ in MODES:
        for i, s in enumerate(stats[mode]):
            w.writerow([label, EDGES[i], EDGES[i + 1], s["power"]["n"], f"{s['power']['mean']:.4g}", f"{s['power']['ci']:.2g}",
                        f"{s['tps']['mean']:.4g}", f"{s['tps']['ci']:.2g}"])

mid = [(a + b) / 2 for a, b in zip(EDGES, EDGES[1:])]
fig, axes = cm.plt.subplots(1, 2, figsize=(cm.FIG_W, 2.6))
for ax, (q, ttl, ylab), letter in zip(axes, [("power", "Average power", "Average power (W)"), ("tps", "Speed", "Speed (tokens/s)")], "ab"):
    tops = []
    for mode, label, color, marker in MODES:
        y = [s[q]["mean"] for s in stats[mode]]
        e = [s[q]["ci"] for s in stats[mode]]
        ax.plot(mid, y, color=color, marker=marker, ms=4.5, lw=1.3, label=label, zorder=3)
        cm.ci_band(ax, mid, y, e, color)
        tops += [a + b for a, b in zip(y, e)]
    ax.axvline(1, color=cm.INK, ls="--", lw=0.9, zorder=2)
    cm.headroom(ax, tops, 1.18)
    ax.text(1.15, ax.get_ylim()[1] * 0.97, "1 min", ha="left", va="top", fontsize=8.5, color=cm.INK)
    ax.set_xlim(0, 10)
    ax.set_xticks(EDGES)
    ax.set_xticklabels(["0", "1", "2.5", "5", "10"])
    ax.grid(axis="x", color="#F0F0F0", linewidth=0.5)
    cm.style(ax, "Minutes into the pass", ylab)
    cm.panel_title(ax, letter, ttl)
handles, labels = axes[0].get_legend_handles_labels()
leg = cm.shared_legend(fig, handles, 2)
cm.finish(fig, axes, leg, "mac_auto_time.png", left=0.1, right=0.985, top=0.83, bottom=0.18, wspace=0.28)

for mode, label, *_ in MODES:
    print(f"{label}: power " + ", ".join(f"{s['power']['mean']:.1f}" for s in stats[mode])
          + " W; speed " + ", ".join(f"{s['tps']['mean']:.1f}" for s in stats[mode]) + " tok/s")
