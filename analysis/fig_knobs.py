"""Power knob figures (one per machine), the RTX clock sweep, all three machines normalised to their
top setting, and model size. usage: uv run --with matplotlib python analysis/fig_knobs.py
"""
import csv
import sys
from pathlib import Path

import numpy as np
from matplotlib.colors import to_rgb
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import *  # noqa: E402

KEYS = ["net_jt", "raw_jt", "tps", "power_raw", "power_net", "idle_w", "lat_p50", "lat_p90", "ttft_p50", "ttft_p90"]


def shades(color, n):
    a, b = np.array(to_rgb("#D2D2D2")), np.array(to_rgb(color))
    return [tuple(np.clip(a + (b - a) * i / (n - 1), 0, 1)) for i in range(n)]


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
GROUP_X = [0, 1, 2, 3.4, 4.4]


def knob_fig(machine, fname, head):
    knobs = KNOBS[machine]
    st = gather(machine, [k for k, _ in knobs])
    write_rows(fname.replace(".png", ".csv"), ["machine", "model", "level", "passes"] + HEAD, stat_rows(machine, st, knobs))
    cols = shades(MACHINE_COLOR[machine], len(knobs))
    fig, axes = plt.subplots(3, 2, figsize=(12, 11.6))
    panels = [("net_jt", "Energy per token,\nnet of idle (J / token)", "Energy per token (net of idle), lower is better"),
              ("tps", "Speed per request (tokens / s)", "Speed, higher is better"),
              ("power_raw", "Average power drawn (W)", "Power drawn during inference"),
              ("ttft_p50", "Median time to first token (ms)", "Time to first token (median), lower is better"),
              ("lat_p50", "Median request latency (s)", "Request latency (median), lower is better"),
              ("lat_p90", "p90 request latency (s)", "Request latency (p90), lower is better")]
    w = 0.8 / len(knobs)
    for ax, (m, ylab, ttl) in zip(axes.flat, panels):
        tops = []
        for i, ((k, kl), c) in enumerate(zip(knobs, cols)):
            xs = [g + (i - (len(knobs) - 1) / 2) * w for g in GROUP_X]
            ys = [st[(key, k)][m]["mean"] for key, _ in MODELS]
            es = [nz(st[(key, k)][m]["ci"]) for key, _ in MODELS]
            ax.bar(xs, ys, w * 0.92, yerr=es, color=c, capsize=2, error_kw={"elinewidth": 0.9, "ecolor": INK})
            if m == "power_raw":
                idle = [st[(key, k)]["idle_w"]["mean"] for key, _ in MODELS]
                ax.bar(xs, idle, w * 0.92, facecolor="none", edgecolor="white", hatch="////", lw=0)
            tops += [y + e for y, e in zip(ys, es)]
        if m == "net_jt":
            for g, (key, _) in zip(GROUP_X, MODELS):
                vals = [st[(key, k)]["net_jt"]["mean"] for k, _ in knobs]
                i = int(np.argmin(vals))
                x = g + (i - (len(knobs) - 1) / 2) * w
                ax.bar([x], [vals[i]], w * 0.92, facecolor="none", edgecolor=INK, lw=1.4)
        ax.set_xticks(GROUP_X)
        ax.set_xticklabels([l.replace(" ", "\n", 1) for _, l in MODELS], fontsize=8.5)
        ax.grid(axis="x", visible=False)
        ax.axvline(2.7, color="#DDDDDD", lw=0.8)
        headroom(ax, tops)
        style(ax, "Model" if m in ("lat_p50", "lat_p90") else None, ylab)
        ax.set_title(ttl, fontsize=10.5, color=INK, pad=6, loc="left")
    handles = [Patch(facecolor=c, label=kl) for (_, kl), c in zip(knobs, cols)]
    handles += [Patch(facecolor="none", edgecolor=INK, lw=1.4, label="lowest energy per token"),
                Patch(facecolor="#BBBBBB", edgecolor="white", hatch="////", label="idle baseline (subtracted)")]
    leg = fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.06, 0.952), ncol=len(handles),
                     fontsize=9, handlelength=1.6, columnspacing=1.4)
    title(fig, head, f"Bars are the mean of 5 passes over the 541 IFEval prompts, one request at a time; whiskers are 95% CI across passes.")
    caption(fig, CAPTIONS[machine])
    fig.subplots_adjust(left=0.075, right=0.99, top=0.895, bottom=0.1, wspace=0.22, hspace=0.4)
    legend_clear(fig, leg, axes.flat)
    save(fig, fname)
    return st


CAPTIONS = {
    "orin-nano": "Energy is the whole module (INA3221 VDD_IN), idle subtracted, divided by generated tokens. Power is the module's average draw while answering.\nLatency is per request, from sending it to its last token. Speed is a request's tokens over its whole time (first token included), averaged over requests. n = 5 passes per bar.",
    "apple-m4": "Energy is CPU + GPU + DRAM from the Apple counters (zeus-apple-silicon), idle subtracted. The modes are macOS Low Power, Automatic and High Power (pmset powermode 1, 0, 2). Automatic draws as much as High\n"
                "Power for about the first minute of load, then less; bars are averages over whole 7 to 27 minute passes. Latency is per request, to its last token. Speed is tokens over request time, first token included. n = 5 passes per bar.",
    "rtx8000": "Energy is GPU (NVML) + CPU package + DRAM (RAPL), idle subtracted. Power limit set with nvidia-smi -pl; 260 W is the card's default. Clocks not pinned.\nLatency is per request, from sending it to its last token. Speed is a request's tokens over its whole time (first token included), averaged over requests. n = 5 passes per bar.",
}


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

    fam = [("Qwen2.5", [k for k, _ in MODELS if not is_llama(k)]), ("Llama 3.2", [k for k, _ in MODELS if is_llama(k)])]
    fig, axes = plt.subplots(3, 2, figsize=(12, 11.2), sharey="row")
    for col, (fname, keys) in enumerate(fam):
        for row, (m, ylab) in enumerate([("net_jt", "Energy per token,\nnet of idle (J / token)"), ("tps", "Speed per request (tokens / s)"),
                                         ("ttft_p50", "Median time to first token (ms)")]):
            ax = axes[row, col]
            best = []
            for key in keys:
                y = [st[(key, c)][m]["mean"] for c in CLOCKS]
                e = [nz(st[(key, c)][m]["ci"]) for c in CLOCKS]
                ax.errorbar(CLOCKS, y, yerr=e, capsize=2, label=LABEL[key], **line_style(key))
                if m == "net_jt":
                    i = int(np.argmin(y))
                    ax.plot([CLOCKS[i]], [y[i]], marker="*", ms=15, color=INK, ls="none", zorder=5)
                    best.append(f"{LABEL[key]}: {CLOCKS[i]} MHz, {y[i]:.3f} J / token")
            if m == "net_jt":
                ax.text(0.97, 0.95, "Lowest energy per token (net of idle)\n" + "\n".join(best), transform=ax.transAxes, ha="right", va="top",
                        fontsize=8.5, color=INK, linespacing=1.4)
            ax.set_xticks([300, 600, 900, 1200, 1500, 1800, 2100])
            ax.set_xlim(200, 2200)
            ax.grid(axis="x", color="#F0F0F0", linewidth=0.5)
            style(ax, "Pinned GPU clock (MHz)" if row == 2 else None, ylab if col == 0 else None)
            if row == 0:
                ax.set_title(f"{fname} models", fontsize=11, color=INK, pad=6, loc="left")
    tops = [st[(k, c)]["net_jt"]["mean"] + nz(st[(k, c)]["net_jt"]["ci"]) for k, _ in MODELS for c in CLOCKS]
    headroom(axes[0, 0], tops, 1.12)
    tops = [st[(k, c)]["tps"]["mean"] + nz(st[(k, c)]["tps"]["ci"]) for k, _ in MODELS for c in CLOCKS]
    headroom(axes[1, 0], tops, 1.12)
    tops = [st[(k, c)]["ttft_p50"]["mean"] + nz(st[(k, c)]["ttft_p50"]["ci"]) for k, _ in MODELS for c in CLOCKS]
    headroom(axes[2, 0], tops, 1.12)
    handles = [Line2D([], [], label=LABEL[k], **line_style(k)) for k, _ in MODELS]
    handles.append(Line2D([], [], marker="*", ms=12, color=INK, ls="none", label="lowest energy per token (net of idle)"))
    leg = fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.06, 0.952), ncol=6, fontsize=9, columnspacing=1.6)
    title(fig, "Quadro RTX 8000: energy per token, speed and time to first token against the pinned GPU clock",
          "Mean of 5 passes over the 541 IFEval prompts, one request at a time; error bars are 95% CI across passes.")
    caption(fig, "Energy per token, net of idle: GPU + CPU package + DRAM energy minus an idle baseline measured at the same pinned clock (about 36 W at 300 MHz, 55 W at 2100 MHz).\n"
            "n = 5 passes per point, except 4 for Llama 3.2 1B at 1050 MHz (one pass dropped: its idle baseline read 50 W against 40 W, raw energy unchanged).")
    fig.subplots_adjust(left=0.075, right=0.99, top=0.895, bottom=0.08, wspace=0.08, hspace=0.3)
    legend_clear(fig, leg, axes.flat)
    save(fig, "rtx_clock_sweep.png")
    return st


NUDGE = {("150 W", "net_jt"): (40, -45, "left"), ("200 W", "net_jt"): (-4, -15, "center"),
         ("150 W", "tps"): (6, -14, "left"), ("200 W", "tps"): (14, -30, "left"), ("Automatic", "tps"): (0, 8, "center")}
SHORT = {"orin-nano": "Orin", "apple-m4": "Mac", "rtx8000": "RTX"}


def normalised_fig(knob_stats):
    rows = []
    fig, axes = plt.subplots(1, 2, figsize=(12, 6.2))
    for machine, st in knob_stats.items():
        knobs = KNOBS[machine]
        top = knobs[-1][0]
        allx, ally = [], {"net_jt": [], "tps": []}
        for key, label in MODELS:
            p_top = st[(key, top)]["power_raw"]["mean"]
            x = [100 * st[(key, k)]["power_raw"]["mean"] / p_top for k, _ in knobs]
            allx.append(x)
            ys = {}
            for m in ("net_jt", "tps"):
                ys[m] = [100 * st[(key, k)][m]["mean"] / st[(key, top)][m]["mean"] for k, _ in knobs]
                ally[m].append(ys[m])
            for (k, kl), a, b, c in zip(knobs, x, ys["net_jt"], ys["tps"]):
                rows.append([MACHINES[machine], label, kl, f"{a:.1f}", f"{b:.1f}", f"{c:.1f}"])
            for ax, m in zip(axes, ("net_jt", "tps")):
                ax.plot(x, ys[m], color=MACHINE_COLOR[machine], lw=0.9, alpha=0.35, ls="--" if is_llama(key) else "-")
        mx = np.mean(allx, axis=0)
        for ax, m in zip(axes, ("net_jt", "tps")):
            my = np.mean(ally[m], axis=0)
            ax.plot(mx, my, color=MACHINE_COLOR[machine], lw=2.2, marker="o", ms=6)
            for (k, kl), a, b in zip(knobs[:-1], mx, my):
                up = machine == "orin-nano" and m == "net_jt"
                off = (-7, 6, "right") if up else (7, -11, "left") if machine == "orin-nano" else (7, -3, "left")
                dx, dy, ha = NUDGE.get((kl, m), off)
                arrow = dict(arrowstyle="-", color=MUTED, lw=0.7) if abs(dy) > 20 else None
                ax.annotate(kl, (a, b), textcoords="offset points", xytext=(dx, dy), ha=ha, fontsize=8, color=INK, arrowprops=arrow)
    write_rows("normalised.csv", ["machine", "model", "level", "power_pct_of_top", "net_jt_pct_of_top", "tps_pct_of_top"], rows)
    labs = [("net_jt", "Energy per token, net of idle\n(% of the top setting)", "Energy per token (net of idle), lower is better"),
            ("tps", "Speed (% of the top setting)", "Speed, higher is better")]
    for ax, (m, ylab, ttl) in zip(axes, labs):
        ax.axhline(100, color="#BBBBBB", lw=0.8, ls=":")
        ax.set_xlim(0, 110)
        ax.set_ylim(0, 300 if m == "net_jt" else 115)
        ax.grid(axis="x", color="#F0F0F0", linewidth=0.5)
        style(ax, "Average power drawn (% of the top setting)", ylab)
        ax.set_title(ttl, fontsize=11, color=INK, pad=6, loc="left")
    handles = [Line2D([], [], color=MACHINE_COLOR[m], lw=2.2, marker="o", label=f"{MACHINES[m]} (mean of 5 models)") for m in knob_stats]
    handles.append(Line2D([], [], color=MUTED, lw=0.9, alpha=0.6, label="one model"))
    leg = fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.06, 0.905), ncol=4, fontsize=9, columnspacing=1.6)
    title(fig, "The three power knobs on one scale: each machine relative to its own top setting",
          "Top settings (100%, 100%): MAXN SUPER (Orin), High Power (Mac), 260 W default limit (RTX). Bold points: mean of the 5 models; thin lines: single models.")
    caption(fig, "Power is the measured average draw while answering (the meter's whole scope, idle included), so every machine's top setting sits at 100%. Lines are drawn in the order of the knob.\n"
            "n = 5 passes per setting and model. Error bars are left off: the 95% CIs across passes are in the per-machine figures (median "
            + ", ".join(f"{np.median([100 * v['net_jt']['ci'] / v['net_jt']['mean'] for v in st.values()]):.1f}% of the mean on the {SHORT[m]}" for m, st in knob_stats.items()) + ").")
    fig.subplots_adjust(left=0.075, right=0.99, top=0.8, bottom=0.17, wspace=0.2)
    legend_clear(fig, leg, axes)
    save(fig, "normalised.png")


def size_fig():
    sizes = {k: (Path.home() / "Honors" / "models" / f"{k}.gguf").stat().st_size / 1e9 for k, _ in MODELS}
    rows = []
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.6))
    order = ["orin-nano", "apple-m4", "rtx8000"]
    for col, machine in enumerate(order):
        k = DEFAULT_KNOB[machine]
        st = {key: {m: summ(runs(machine, key, k), m) for m in KEYS} for key, _ in MODELS}
        for key, label in MODELS:
            s = st[key]
            rows.append([MACHINES[machine], label, f"{sizes[key]:.3f}", s["net_jt"]["n"],
                         f"{s['net_jt']['mean']:.5g}", f"{s['net_jt']['ci']:.3g}", f"{s['tps']['mean']:.5g}", f"{s['tps']['ci']:.3g}",
                         f"{s['tps']['mean'] * sizes[key]:.1f}"])
        for row, (m, ylab) in enumerate([("net_jt", "Energy per token,\nnet of idle (J / token)"), ("tps", "Speed per request (tokens / s)")]):
            ax = axes[row, col]
            tops = []
            for fam in (False, True):
                keys = [key for key, _ in MODELS if is_llama(key) == fam]
                xs = [sizes[key] for key in keys]
                ys = [st[key][m]["mean"] for key in keys]
                es = [nz(st[key][m]["ci"]) for key in keys]
                ax.plot(xs, ys, color=MUTED, ls="--" if fam else "-", lw=1.2, zorder=1)
                for key, x, y, e in zip(keys, xs, ys, es):
                    ax.errorbar([x], [y], yerr=[e], capsize=2, zorder=3, **{**line_style(key), "ls": "none"})
                tops += [y + e for y, e in zip(ys, es)]
            q, l = st["qwen2.5-3b-instruct-q4_k_m"][m]["mean"], st["Llama-3.2-3B-Instruct-Q4_K_M"][m]["mean"]
            ax.annotate(f"Llama 3B / Qwen 3B: {l / q:.2f}x", xy=(0.03, 0.93), xycoords="axes fraction", fontsize=8.5, color=INK)
            ax.set_xlim(0, 2.4)
            headroom(ax, tops, 1.2)
            style(ax, "Model file size (GB, Q4_K_M)" if row == 1 else None, ylab if col == 0 else None)
            if row == 0:
                ax.set_title(f"{MACHINES[machine]} ({dict(KNOBS[machine])[k]})", fontsize=10.5, color=INK, pad=6, loc="left")
    write_rows("model_size.csv", ["machine", "model", "file_gb", "passes", "net_jt", "net_jt_ci95", "tps", "tps_ci95", "tps_x_gb"], rows)
    handles = [Line2D([], [], label=LABEL[k], **line_style(k)) for k, _ in MODELS]
    leg = fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.06, 0.935), ncol=5, fontsize=9, columnspacing=1.6)
    title(fig, "Model size and family: energy per token and speed at each machine's default setting",
          "Mean of 5 passes over the 541 IFEval prompts, one request at a time; error bars are 95% CI. Each panel has its own scale from zero.")
    caption(fig, "Qwen2.5 0.5B, 1.5B and 3B joined by a solid line, Llama 3.2 1B and 3B by a dashed line. File size is the GGUF on disk. n = 5 passes per point.")
    fig.subplots_adjust(left=0.07, right=0.99, top=0.85, bottom=0.1, wspace=0.22, hspace=0.3)
    legend_clear(fig, leg, axes.flat)
    save(fig, "model_size.png")


if __name__ == "__main__":
    ks = {
        "orin-nano": knob_fig("orin-nano", "knob_orin.png", "Jetson Orin Nano Super: power mode"),
        "apple-m4": knob_fig("apple-m4", "knob_mac.png", "Apple M4 Pro: macOS power mode"),
        "rtx8000": knob_fig("rtx8000", "knob_rtx_cap.png", "Quadro RTX 8000: GPU power limit"),
    }
    clock_fig()
    normalised_fig(ks)
    size_fig()
