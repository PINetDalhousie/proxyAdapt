"""Power knob figures (one per machine), the RTX clock sweep, all three machines normalised to their
top setting, and model size. usage: uv run --with matplotlib python analysis/fig_knobs.py
"""
import csv
import sys
from pathlib import Path

import numpy as np
from matplotlib.colors import TwoSlopeNorm
from matplotlib.patches import FancyBboxPatch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import *  # noqa: E402

KEYS = ["net_jt", "raw_jt", "tps", "power_raw", "power_net", "idle_w", "lat_p50", "lat_p90", "ttft_p50", "ttft_p90"]


def gather(machine, knobs, clients=1):
    out = {}
    for key, _ in MODELS:
        for k in knobs:
            ps = runs(machine, key, k, clients)
            out[(key, k)] = {m: summ(ps, m) for m in KEYS}
    return out


def write_rows(name, header, rows):
    with open(OUT / name, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def stat_rows(machine, st, knobs, extra=None):
    rows = []
    for key, label in MODELS:
        for k, kl in knobs:
            s = st[(key, k)]
            rows.append([MACHINES[machine], label, kl] + ([extra(k)] if extra else []) + [s["net_jt"]["n"]]
                        + [f"{s[m][f]:.5g}" for m in KEYS for f in ("mean", "ci")])
    return rows


HEAD = [f"{m}{s}" for m in KEYS for s in ("", "_ci95")]




SLOTS = [0, 1, 2, 3.4, 4.4]
BAR_W = 0.165
KNOB_PANELS = [("net_jt", "Energy per token", "Energy per token,\nnet of idle (J/token)"),
               ("tps", "Speed per request", "Speed per request\n(tokens/s)"),
               ("ttft_p50", "Median TTFT", "Median time to\nfirst token (ms)")]
TICK = {"MAXN SUPER": "MAXN\nSUPER", "Low Power": "Low", "Automatic": "Auto", "High Power": "High", "100 W": "100", "150 W": "150", "200 W": "200", "260 W": "260"}


def knob_fig(machine, fname, xlabel, boxed, claim):
    knobs = KNOBS[machine]
    st = gather(machine, [k for k, _ in knobs])
    write_rows(fname.replace(".png", ".csv"), ["machine", "model", "level", "passes"] + HEAD, stat_rows(machine, st, knobs))
    fig, axes = plt.subplots(1, 3, figsize=(FIG_W, 2.8))
    g_box = [k for k, _ in knobs].index(boxed)
    box = None
    for ax, (m, ttl, ylab), letter in zip(axes, KNOB_PANELS, "abc"):
        tops, group_top = [], 0
        for g, (k, _) in enumerate(knobs):
            for slot, (key, _) in zip(SLOTS, MODELS):
                x = g + (slot - 2.2) * BAR_W
                mean, ci = st[(key, k)][m]["mean"], nz(st[(key, k)][m]["ci"])
                ax.bar([x], [mean], BAR_W * 0.94, yerr=[ci], color=COLOR[key], edgecolor=INK, linewidth=0.35, capsize=1.2,
                       error_kw={"elinewidth": 0.6, "ecolor": INK, "capthick": 0.6})
                tops.append(mean + ci)
                if g == g_box:
                    group_top = max(group_top, mean + ci)
        ax.set_xlim(-0.55, len(knobs) - 0.45)
        ax.set_xticks(range(len(knobs)))
        ax.set_xticklabels([TICK.get(l, l) for _, l in knobs])
        ax.grid(axis="x", visible=False)
        top = max(tops)
        if m == "net_jt":
            ax.set_ylim(0, max(1.18 * top, 1.06 * group_top / 0.7))
            box = (ax, group_top)
        else:
            headroom(ax, tops, 1.1)
        style(ax, xlabel, ylab)
        panel_title(ax, letter, ttl)
    leg = shared_legend(fig, bar_handles(), 6)
    fig.subplots_adjust(left=0.115, right=0.995, top=0.83, bottom=0.18, wspace=0.62)
    ax, group_top = box
    (x0, x1), (y0, y1) = ax.get_xlim(), ax.get_ylim()
    pos = ax.get_position()
    sx, sy = pos.width * FIG_W / (x1 - x0), pos.height * fig.get_figheight() / (y1 - y0)
    left, right = g_box + (SLOTS[0] - 2.2) * BAR_W - BAR_W / 2, g_box + (SLOTS[-1] - 2.2) * BAR_W + BAR_W / 2
    bottom, top = -0.025 * y1, 1.06 * group_top
    ax.add_patch(FancyBboxPatch((left, bottom), right - left, top - bottom, boxstyle="round,pad=0,rounding_size=0.08",
                                mutation_aspect=sx / sy, fill=False, ec="black", lw=0.9, zorder=6, clip_on=False))
    ax.text(left, top + 0.02 * y1, claim, ha="left", va="bottom", fontsize=8.5, color=INK, linespacing=1.1)
    finish(fig, axes, leg, fname, left=0.115, right=0.995, top=0.83, bottom=0.18, wspace=0.62)
    return st


def clock_fig():
    st = {}
    for key, _ in MODELS:
        for c in CLOCKS:
            ps = runs("rtx8000", key, f"clk-{c}")
            st[(key, c)] = {m: summ(ps, m) for m in KEYS}
    rows = []
    for key, label in MODELS:
        for c in CLOCKS:
            s = st[(key, c)]
            rows.append([label, c, s["net_jt"]["n"]] + [f"{s[m][f]:.5g}" for m in KEYS for f in ("mean", "ci")])
    write_rows("rtx_clock_sweep.csv", ["model", "clock_mhz", "passes"] + HEAD, rows)

    fig, axes = plt.subplots(1, 2, figsize=(FIG_W, 2.8))
    panels = [("net_jt", "Energy per token", "Energy per token,\nnet of idle (J/token)"),
              ("tps", "Speed per request", "Speed (% of its value\nat 2100 MHz)")]
    for ax, (m, ttl, ylab), letter in zip(axes, panels, "ab"):
        tops = []
        for key, _ in MODELS:
            y = [st[(key, c)][m]["mean"] for c in CLOCKS]
            e = [nz(st[(key, c)][m]["ci"]) for c in CLOCKS]
            if m == "tps":
                top = st[(key, 2100)][m]["mean"]
                y, e = [100 * v / top for v in y], [100 * v / top for v in e]
            ax.plot(CLOCKS, y, **line_style(key))
            ci_band(ax, CLOCKS, y, e, COLOR[key])
            tops += [a + b for a, b in zip(y, e)]
            if m == "net_jt":
                i = int(np.argmin(y))
                ring(ax, CLOCKS[i], y[i])
        if m == "net_jt":
            ax.axvspan(900, 1200, color="#000000", alpha=0.07, lw=0)
            headroom(ax, tops, 1.1)
            ax.text(1050, ax.get_ylim()[1] * 0.97, "900 to\n1200 MHz", ha="center", va="top", fontsize=8.5, color=INK)
        else:
            ax.set_ylim(0, 112)
        ax.set_xticks([300, 600, 900, 1200, 1500, 1800, 2100])
        ax.set_xticklabels(["300", "600", "900", "1200", "1500", "1800", "2100"])
        ax.set_xlim(200, 2200)
        ax.grid(axis="x", color="#F0F0F0", linewidth=0.5)
        style(ax, "Pinned GPU clock (MHz)", ylab)
        panel_title(ax, letter, ttl)
    leg = shared_legend(fig, model_handles(), 6)
    finish(fig, axes, leg, "rtx_clock_sweep.png", left=0.115, right=0.985, top=0.83, bottom=0.17, wspace=0.42)
    return st


def normalised_fig(knob_stats):
    rows = []
    cells = {"net_jt": [], "tps": []}
    groups = []
    for machine, st in knob_stats.items():
        knobs = KNOBS[machine]
        top = knobs[-1][0]
        grid = {m: {k: [] for k, _ in knobs} for m in cells}
        for key, label in MODELS:
            p_top = st[(key, top)]["power_raw"]["mean"]
            x = [100 * st[(key, k)]["power_raw"]["mean"] / p_top for k, _ in knobs]
            ys = {m: [100 * st[(key, k)][m]["mean"] / st[(key, top)][m]["mean"] for k, _ in knobs] for m in cells}
            for (k, kl), a, b, c in zip(knobs, x, ys["net_jt"], ys["tps"]):
                rows.append([MACHINES[machine], label, kl, f"{a:.1f}", f"{b:.1f}", f"{c:.1f}"])
            for m in cells:
                for (k, _), v in zip(knobs, ys[m]):
                    grid[m][k].append(v)
        for k, kl in knobs[:-1]:
            for m in cells:
                cells[m].append(grid[m][k])
        groups.append((SHORT[machine], [kl for _, kl in knobs[:-1]]))
    write_rows("normalised.csv", ["machine", "model", "level", "power_pct_of_top", "net_jt_pct_of_top", "tps_pct_of_top"], rows)

    row_labels = [kl for _, ls in groups for kl in ls]
    cols = [0, 1, 2, 4, 5]
    fig, axes = plt.subplots(1, 2, figsize=(FIG_W, 3.2))
    cmap = plt.get_cmap("PRGn").copy()
    cmap.set_bad("white")
    panels = [("net_jt", "Energy per token", TwoSlopeNorm(100, 30, 270)),
              ("tps", "Speed per request", TwoSlopeNorm(100, 15, 115))]
    for ax, (m, ttl, norm), letter in zip(axes, panels, "ab"):
        mat = np.full((len(row_labels), 6), np.nan)
        for r, vals in enumerate(cells[m]):
            mat[r, cols] = vals
        ax.pcolormesh(np.ma.masked_invalid(mat), cmap=cmap, norm=norm, edgecolors="white", linewidth=1.0)
        for r in range(len(row_labels)):
            for c in cols:
                rgb = cmap(norm(mat[r, c]))[:3]
                lum = 0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2]
                ax.text(c + 0.5, r + 0.5, f"{mat[r, c]:.0f}", ha="center", va="center", fontsize=8.5,
                        color="white" if lum < 0.5 else INK)
        ax.set_xlim(0, 6)
        ax.set_ylim(len(row_labels), 0)
        ax.set_yticks([r + 0.5 for r in range(len(row_labels))])
        ax.set_yticklabels(row_labels if letter == "a" else [])
        ax.set_xticks([c + 0.5 for c in cols])
        ax.set_xticklabels([f'{v}B' for v in SIZE_LABELS])
        ax.tick_params(length=0)
        ax.grid(False)
        for sp in ax.spines.values():
            sp.set_visible(False)
        tr = ax.get_xaxis_transform()
        for part, name in (([0.5, 1.5, 2.5], "Qwen2.5"), ([4.5, 5.5], "Llama 3.2")):
            ax.text(sum(part) / len(part), -0.1, name, transform=tr, ha="center", va="top", fontsize=9)
        r0 = 0
        for name, ls in groups:
            if letter == "a":
                ax.annotate(name, xy=(0, r0 + len(ls) / 2), xycoords=("axes fraction", "data"), xytext=(-68, 0), textcoords="offset points",
                            rotation=90, ha="center", va="center", fontsize=9, fontweight="bold", color=INK)
            r0 += len(ls)
            if r0 < len(row_labels):
                ax.axhline(r0, color="white", lw=3)
        panel_title(ax, letter, ttl)
    fig.subplots_adjust(left=0.2, right=0.995, top=0.91, bottom=0.14, wspace=0.12)
    save(fig, "normalised.png")


def size_fig():
    sizes = {k: (Path.home() / "Honors" / "models" / f"{k}.gguf").stat().st_size / 1e9 for k, _ in MODELS}
    read = {r["model"]: int(r["read_bytes"]) / 1e9 for r in csv.DictReader(open(OUT / "model_bytes.csv"))}
    rows = []
    fig, axes = plt.subplots(1, 3, figsize=(FIG_W, 2.8))
    for ax, machine, letter in zip(axes, ["orin-nano", "apple-m4", "rtx8000"], "abc"):
        k = DEFAULT_KNOB[machine]
        st = {key: {m: summ(runs(machine, key, k), m) for m in KEYS} for key, _ in MODELS}
        for key, label in MODELS:
            s = st[key]
            rows.append([MACHINES[machine], label, f"{sizes[key]:.3f}", s["net_jt"]["n"],
                         f"{s['net_jt']['mean']:.5g}", f"{s['net_jt']['ci']:.3g}", f"{s['tps']['mean']:.5g}", f"{s['tps']['ci']:.3g}",
                         f"{s['tps']['mean'] * sizes[key]:.1f}"])
        tops = []
        for fam in (False, True):
            keys = [key for key, _ in MODELS if is_llama(key) == fam]
            xs = [read[key] for key in keys]
            ys = [st[key]["net_jt"]["mean"] for key in keys]
            es = [nz(st[key]["net_jt"]["ci"]) for key in keys]
            fam_color = COLOR[keys[0 if fam else 1]]
            ax.plot(xs, ys, color=fam_color, ls="--" if fam else "-", lw=1.0, zorder=2)
            ci_band(ax, xs, ys, es, fam_color)
            for key, x, y in zip(keys, xs, ys):
                ax.plot([x], [y], **{**line_style(key), "ls": "none"}, zorder=3)
            tops += [y + e for y, e in zip(ys, es)]
        q, l = st["qwen2.5-3b-instruct-q4_k_m"]["net_jt"]["mean"], st["Llama-3.2-3B-Instruct-Q4_K_M"]["net_jt"]["mean"]
        lx = read["Llama-3.2-3B-Instruct-Q4_K_M"]
        ring(ax, lx, l)
        ax.set_xscale("log")
        ax.set_xlim(0.3, 3.4)
        ax.set_xticks([0.5, 1, 2])
        ax.set_xticklabels(["0.5", "1", "2"])
        ax.minorticks_off()
        headroom(ax, tops, 1.1)
        callout(ax, (lx, l), f"Llama 3B vs\nQwen 3B: {l / q:.2f}x", (0.03, 0.97), relpos=(1.0, 0.5))
        ax.grid(axis="x", color="#F0F0F0", linewidth=0.5)
        style(ax, "GB read per token (log scale)", "Energy per token,\nnet of idle (J/token)" if letter == "a" else None)
        panel_title(ax, letter, MACHINES[machine])
    write_rows("model_size.csv", ["machine", "model", "file_gb", "passes", "net_jt", "net_jt_ci95", "tps", "tps_ci95", "tps_x_gb"], rows)
    leg = shared_legend(fig, model_handles(), 6)
    finish(fig, axes, leg, "model_size.png", left=0.125, right=0.995, top=0.83, bottom=0.17, wspace=0.5)


SHORT = {"orin-nano": "Orin", "apple-m4": "Mac", "rtx8000": "RTX"}


if __name__ == "__main__":
    ks = {
        "orin-nano": knob_fig("orin-nano", "knob_orin.png", "Power mode", "pm-15w", "lowest for\nall five\nmodels"),
        "apple-m4": knob_fig("apple-m4", "knob_mac.png", "macOS power mode", "pm-low", "lowest for\nall five\nmodels"),
        "rtx8000": knob_fig("rtx8000", "knob_rtx_cap.png", "Power limit (W)", "pl-100", "highest for\nfour of five\nmodels"),
    }
    clock_fig()
    normalised_fig(ks)
    size_fig()
