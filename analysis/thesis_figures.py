"""Thesis figures: Orin power modes, RTX 8000 clock sweep, RTX 8000 concurrency.

usage: uv run --with matplotlib python analysis/thesis_figures.py
Reads the logs under data/ and writes PNGs and CSVs of the plotted values to figures/thesis/.
Per-pass values are the same ones analysis/pass_variance.py, clock_sweep.py and concurrency.py
compute; error bars are 95% confidence intervals across passes (t distribution).
"""
import csv
import re
import statistics
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
OUT = ROOT / "figures" / "thesis"
OUT.mkdir(parents=True, exist_ok=True)

T95 = {2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776, 6: 2.571}
TRIAL = re.compile(
    r"\(measure\).*?tok=(\d+).*?tok/s=([\d.]+)"
)
JOULES = re.compile(r"J_raw=(-?[\d.]+) J_idle=(-?[\d.]+) J_net=(-?[\d.]+)")
POOL = re.compile(
    r"\(measure\).*?J_raw=(-?[\d.]+) J_idle=(-?[\d.]+) J_net=(-?[\d.]+).*?tok=(\d+) ttft=([\d.]+)ms tok/s=([\d.]+)"
)

MODELS = [
    ("qwen2.5-0.5b-instruct-q4_k_m", "Qwen2.5 0.5B"),
    ("Llama-3.2-1B-Instruct-Q4_K_M", "Llama 3.2 1B"),
    ("qwen2.5-1.5b-instruct-q4_k_m", "Qwen2.5 1.5B"),
    ("qwen2.5-3b-instruct-q4_k_m", "Qwen2.5 3B"),
]
MODEL_COLORS = ["#0072B2", "#E69F00", "#009E73", "#CC79A7"]
INK = "#222222"
MUTED = "#8A8A8A"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": MUTED,
    "axes.labelcolor": INK,
    "xtick.color": INK,
    "ytick.color": INK,
    "axes.grid": True,
    "axes.axisbelow": True,
    "grid.color": "#E6E6E6",
    "grid.linewidth": 0.6,
    "axes.grid.axis": "y",
})


def place_legend(ax, ncol):
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.01, 1, 0.15), mode="expand",
              ncol=ncol, frameon=False, borderaxespad=0, handlelength=1.4,
              columnspacing=1.4, fontsize=9)


def headroom(ax, tops):
    top = max([t for t in tops if t is not None and not np.isnan(t)] or [1])
    ax.set_ylim(0, top * 1.18)


def assert_legend_clear(ax):
    ax.figure.canvas.draw()
    leg = ax.get_legend().get_window_extent()
    assert not any(p.get_window_extent().overlaps(leg) for p in ax.patches)
    assert not any(ln.get_window_extent().overlaps(leg) for ln in ax.lines)
    assert not leg.overlaps(ax.get_window_extent())


def ci95(xs):
    n = len(xs)
    if n < 2:
        return statistics.mean(xs), float("nan")
    return statistics.mean(xs), T95[n] * statistics.stdev(xs) / n ** 0.5


def read_full(path):
    """Net and raw J/token over measurable trials, mean per-trial tok/s."""
    net = raw = 0.0
    tok = 0
    speeds = []
    for line in path.read_text().splitlines():
        t = TRIAL.search(line)
        if not t:
            continue
        speeds.append(float(t[2]))
        if j := JOULES.search(line):
            raw += float(j[1])
            net += float(j[3])
            tok += int(t[1])
    return net / tok, raw / tok, statistics.mean(speeds)


def read_pool(path):
    raw = net = tok = 0.0
    speeds = []
    for line in path.read_text().splitlines():
        if m := POOL.search(line):
            raw += float(m[1])
            net += float(m[3])
            tok += int(m[4])
            speeds.append(float(m[6]))
    if not tok:
        return None
    return net / tok, raw / tok, statistics.mean(speeds)


def write_csv(name, header, rows):
    with open(OUT / name, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def caption(fig, text):
    fig.text(0.01, 0.01, text, ha="left", va="bottom", fontsize=8.5, color="#555555")


def style_ax(ax, xlabel=None, ylabel=None):
    if xlabel:
        ax.set_xlabel(xlabel)
    if ylabel:
        ax.set_ylabel(ylabel)
    ax.tick_params(length=3, labelsize=9)


def fig_orin():
    modes = [("pm-15w", "15 W", "#B8B8B8"), ("pm-25w", "25 W", "#6F8FAF"), ("pm-maxn-super", "MAXN SUPER", "#0072B2")]
    folder = DATA / "orin-nano" / "llamacpp_ifeval"
    cells = defaultdict(list)
    for key, label in MODELS:
        for knob, _, _ in modes:
            pat = re.compile(rf"{re.escape(key)}__{re.escape(knob)}(?:-r\d+)?__n541\.log$")
            for p in sorted(folder.glob("*__n541.log")):
                if pat.match(p.name):
                    cells[(key, knob)].append(read_full(p))
    rows = []
    stats = {}
    for key, label in MODELS:
        for knob, mlabel, _ in modes:
            v = cells[(key, knob)]
            n = len(v)
            jt, jt_ci = ci95([x[0] for x in v])
            ts, ts_ci = ci95([x[2] for x in v])
            stats[(key, knob)] = (jt, jt_ci, ts, ts_ci)
            rows.append([label, mlabel, n, f"{jt:.4f}", f"{jt_ci:.4f}", f"{ts:.2f}", f"{ts_ci:.2f}"])
    write_csv("orin_power_modes.csv", ["model", "power_mode", "passes", "net_J_per_token", "net_J_per_token_ci95", "tok_per_s", "tok_per_s_ci95"], rows)

    fig, axes = plt.subplots(2, 4, figsize=(13, 6.6))
    x = np.arange(len(modes))
    for col, (key, label) in enumerate(MODELS):
        for row, (idx, ylab) in enumerate([(0, "net energy (J / token)"), (2, "speed (tokens / s)")]):
            ax = axes[row, col]
            vals = [stats[(key, k)][idx] for k, _, _ in modes]
            errs = [stats[(key, k)][idx + 1] for k, _, _ in modes]
            ax.bar(x, vals, 0.65, yerr=errs, capsize=3, color=[c for _, _, c in modes],
                   error_kw={"elinewidth": 1.1, "ecolor": INK})
            for xi, v, e in zip(x, vals, errs):
                ax.text(xi, v + e + max(vals) * 0.02, f"{v:.3g}", ha="center", va="bottom", fontsize=8.5, color=INK)
            ax.set_xticks(x)
            ax.set_xticklabels([m for _, m, _ in modes], fontsize=8.5)
            headroom(ax, [v + e for v, e in zip(vals, errs)])
            style_ax(ax, ylabel=ylab if col == 0 else None)
            if row == 0:
                ax.set_title(label, fontsize=11, fontweight="bold", color=INK, pad=8)
    fig.suptitle("Jetson Orin Nano Super: power mode against energy and speed (llama.cpp, full IFEval)",
                 x=0.01, ha="left", fontsize=12.5, fontweight="bold", y=0.985)
    fig.text(0.01, 0.925, "Lower J / token is better; each panel has its own scale from zero. n = 5 passes, 95% CI across passes.",
             fontsize=9.5, color="#555555")
    caption(fig, "Energy is the whole module (INA3221 VDD_IN) minus the idle baseline, divided by generated tokens. Bars are the mean of 5 passes; whiskers are 95% CI.")
    fig.subplots_adjust(left=0.065, right=0.99, top=0.88, bottom=0.12, wspace=0.32, hspace=0.3)
    fig.savefig(OUT / "orin_power_modes.png", dpi=200)
    plt.close(fig)
    return stats


def fig_clock():
    folder = DATA / "rtx8000" / "llamacpp_ifeval"
    name = re.compile(r"(?P<model>.+)__clk-(?P<clk>\d+)-soc\d+__n541\.log$")
    cells = defaultdict(list)
    for p in folder.glob("*__n541.log"):
        if m := name.match(p.name):
            cells[(m["model"], int(m["clk"]))].append(read_full(p))
    clocks = sorted({c for _, c in cells})
    rows = []
    stats = {}
    for key, label in MODELS:
        for c in clocks:
            v = cells[(key, c)]
            net, net_ci = ci95([a[0] for a in v])
            raw, raw_ci = ci95([a[1] for a in v])
            ts, _ = ci95([a[2] for a in v])
            stats[(key, c)] = (net, net_ci, raw, raw_ci, ts)
            rows.append([label, c, len(v), f"{net:.4f}", f"{net_ci:.4f}", f"{raw:.4f}", f"{raw_ci:.4f}", f"{ts:.1f}"])
    write_csv("rtx_clock_sweep.csv", ["model", "clock_mhz", "passes", "net_J_per_token", "net_ci95", "raw_J_per_token", "raw_ci95", "tok_per_s"], rows)

    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.4))
    for ax, (key, label), color in zip(axes.flat, MODELS, MODEL_COLORS):
        raw = [stats[(key, c)][2] for c in clocks]
        raw_e = [stats[(key, c)][3] for c in clocks]
        net = [stats[(key, c)][0] for c in clocks]
        net_e = [stats[(key, c)][1] for c in clocks]
        ax.errorbar(clocks, raw, yerr=raw_e, color=color, marker="o", ms=5, lw=1.8, capsize=2.5, label="raw (idle not subtracted)")
        ax.errorbar(clocks, net, yerr=net_e, color=color, marker="s", ms=5, lw=1.5, ls="--", mfc="white", capsize=2.5, label="net (idle subtracted)")
        best = clocks[int(np.argmin(net))]
        bn = stats[(key, best)][0]
        ax.plot([best], [bn], marker="*", ms=15, color=INK, ls="none", zorder=5, label=f"lowest net: {best} MHz")
        ax.annotate(f"{bn:.3g}", (best, bn), textcoords="offset points", xytext=(0, -17), ha="center", fontsize=9, color=INK)
        ax.set_xticks([300, 600, 900, 1200, 1500, 1800, 2100])
        headroom(ax, [r + e for r, e in zip(raw, raw_e)] + [n + e for n, e in zip(net, net_e)])
        ax.set_xlim(200, 2200)
        ax.grid(axis="x", color="#F0F0F0", linewidth=0.5)
        style_ax(ax, "GPU clock (MHz)", "energy (J / token)")
        ax.set_title(label, fontsize=11, fontweight="bold", color=INK, pad=30)
        place_legend(ax, 3)
        assert_legend_clear(ax)
    fig.suptitle("Quadro RTX 8000: energy per token against pinned GPU clock (llama.cpp, full IFEval)",
                 x=0.01, ha="left", fontsize=12.5, fontweight="bold", y=0.985)
    fig.text(0.01, 0.93, "Lower is better; each panel has its own scale from zero. n = 5 passes, 95% CI across passes.",
             fontsize=9.5, color="#555555")
    caption(fig, "Energy is GPU + CPU package + DRAM. The idle baseline rises with the pinned clock (about 36 W at 300 MHz to 55 W at 2100 MHz), so net sits further below raw at high clocks.")
    fig.subplots_adjust(left=0.07, right=0.985, top=0.86, bottom=0.095, wspace=0.22, hspace=0.42)
    fig.savefig(OUT / "rtx_clock_sweep.png", dpi=200)
    plt.close(fig)
    return stats, clocks


def fig_concurrency():
    machine = "rtx8000"
    knob = "clk-default-soc"
    bad = {"llamacpp_ifeval-c2/Llama-3.2-1B-Instruct-Q4_K_M__clk-default-soc__n1.log"}
    cells = defaultdict(list)
    for c in (2, 4, 8, 16, 32):
        d = DATA / machine / f"llamacpp_ifeval-c{c}"
        if not d.exists():
            continue
        pat = re.compile(rf"(.+)__{re.escape(knob)}(?:-r\d+)?__n1\.log$")
        for p in sorted(d.glob("*__n1.log")):
            if f"{d.name}/{p.name}" in bad:
                continue
            if (m := pat.match(p.name)) and (v := read_pool(p)):
                cells[(m[1], c)].append(v)
    pat = re.compile(rf"(.+)__{re.escape(knob)}(?:\d+|-r\d+)?__n541\.log$")
    for p in sorted((DATA / machine / "llamacpp_ifeval").glob("*__n541.log")):
        if (m := pat.match(p.name)) and (v := read_pool(p)):
            cells[(m[1], 1)].append(v)
    clients = sorted({c for _, c in cells})
    rows = []
    stats = {}
    for key, label in MODELS:
        for c in clients:
            v = cells[(key, c)]
            net, net_ci = ci95([a[0] for a in v])
            raw, raw_ci = ci95([a[1] for a in v])
            ts, ts_ci = ci95([a[2] for a in v])
            stats[(key, c)] = (net, net_ci, ts, ts_ci)
            rows.append([label, c, len(v), f"{net:.4f}", f"{net_ci:.4f}", f"{raw:.4f}", f"{raw_ci:.4f}", f"{ts:.1f}", f"{ts_ci:.1f}"])
    write_csv("rtx_concurrency.csv", ["model", "clients", "passes", "net_J_per_token", "net_ci95", "raw_J_per_token", "raw_ci95", "tok_per_s", "tok_per_s_ci95"], rows)

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 5.4))
    for ax, (idx, ylab) in zip(axes, [(0, "net energy (J / token)"), (2, "throughput (tokens / s)")]):
        tops = []
        for (key, label), color in zip(MODELS, MODEL_COLORS):
            y = [stats[(key, c)][idx] for c in clients]
            e = [stats[(key, c)][idx + 1] for c in clients]
            ax.errorbar(clients, y, yerr=e, color=color, marker="o", ms=5, lw=1.8, capsize=2.5, label=label)
            tops += [a + b for a, b in zip(y, e)]
        ax.set_xscale("log", base=2)
        ax.set_xticks(clients)
        ax.set_xticklabels([str(c) for c in clients])
        ax.minorticks_off()
        ax.set_xlim(0.85, max(clients) * 1.18)
        headroom(ax, tops)
        ax.grid(axis="x", color="#F0F0F0", linewidth=0.5)
        style_ax(ax, "concurrent clients", ylab)
        place_legend(ax, 4)
        assert_legend_clear(ax)
    fig.suptitle("Quadro RTX 8000: energy and throughput against concurrent clients (llama.cpp, full IFEval)",
                 x=0.01, ha="left", fontsize=12.5, fontweight="bold", y=0.985)
    fig.text(0.01, 0.925, "Left: lower is better. Right: higher is better. n = 5 passes, 95% CI across passes (4 for Llama 3.2 1B at 2 clients).",
             fontsize=9.5, color="#555555")
    caption(fig, "Energy is GPU + CPU package + DRAM minus idle, divided by tokens from all clients. 1 client is the one-at-a-time run; throughput there is mean per-request speed. Clients on a log2 axis.")
    fig.subplots_adjust(left=0.07, right=0.985, top=0.80, bottom=0.17, wspace=0.2)
    fig.savefig(OUT / "rtx_concurrency.png", dpi=200)
    plt.close(fig)
    return stats, clients


if __name__ == "__main__":
    fig_orin()
    fig_clock()
    fig_concurrency()
    print("wrote", sorted(p.name for p in OUT.iterdir()))
