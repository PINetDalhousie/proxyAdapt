"""Energy, throughput and latency against the number of users, for every model on every machine."""
import csv
import textwrap

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

import common as cm

MACHINES = [
    ("orin-nano", [1, 2, 4, 8, 16]),
    ("apple-m4", [1, 2, 4, 8]),
    ("rtx8000", [1, 2, 4, 8, 16, 32, 64, 128]),
]
SHORT = {"rtx8000": "the RTX 8000", "orin-nano": "the Orin Nano", "apple-m4": "the M4 Pro"}
METRICS = ["net_jt", "raw_jt", "agg_tps", "lat_p50", "lat_p90", "ttft_mean", "power_raw"]
FOCUS = ("qwen2.5-3b-instruct-q4_k_m", 8)

ENERGY = ("net_jt", "Energy per token,\nnet of idle (J / token)")
TPS = ("agg_tps", "Throughput (tokens / s)")
P50 = ("lat_p50", "Median latency (s)")
P90 = ("lat_p90", "p90 latency (s)")
TTFT = ("ttft_mean", "Mean TTFT (ms)")

stats = {}
counts = {}
for machine, clients in MACHINES:
    knob = cm.DEFAULT_KNOB[machine]
    for key, _ in cm.MODELS:
        for c in clients:
            passes = cm.runs(machine, key, knob, c)
            counts[(machine, key, c)] = len(passes)
            stats[(machine, key, c)] = {m: cm.summ(passes, m) for m in METRICS}


def write_csv():
    head = ["machine", "model", "clients", "n"]
    for m in METRICS:
        head += [m, m + "_ci95"]
    with open(cm.OUT / "concurrency.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(head)
        for machine, clients in MACHINES:
            for key, label in cm.MODELS:
                for c in clients:
                    row = [machine, label, c, counts[(machine, key, c)]]
                    for m in METRICS:
                        s = stats[(machine, key, c)][m]
                        row += [f"{s['mean']:.4g}", f"{s['ci']:.2g}"]
                    w.writerow(row)


def short_list(xs):
    xs = [str(x) for x in xs]
    if len(xs) == 1:
        return xs[0]
    return ", ".join(xs[:-1]) + " and " + xs[-1]


def n4_text():
    bad = {}
    for (machine, key, c), n in counts.items():
        if n != 5:
            bad.setdefault((machine, key, n), []).append(c)
    parts = []
    for (machine, key, n), cs in bad.items():
        parts.append(f"n = {n} for {cm.LABEL[key]} on {SHORT[machine]} at {short_list(cs)} users")
    return "; ".join(parts)


def row_label(machine):
    knob = dict(cm.KNOBS[machine])[cm.DEFAULT_KNOB[machine]]
    return textwrap.fill(cm.MACHINES[machine], 12) + f"\n({knob})"


def draw(ax, machine, clients, metric, ylabel, last_row):
    tops = []
    for key, _ in cm.MODELS:
        y = [stats[(machine, key, c)][metric]["mean"] for c in clients]
        e = [cm.nz(stats[(machine, key, c)][metric]["ci"]) for c in clients]
        ax.errorbar(clients, y, yerr=e, capsize=2.5, elinewidth=1, **cm.line_style(key))
        tops += [a + b for a, b in zip(y, e)]
    ax.set_xscale("log", base=2)
    ax.set_xticks(clients)
    ax.set_xticklabels([str(c) for c in clients])
    ax.minorticks_off()
    ax.set_xlim(0.85, max(clients) * 1.18)
    cm.headroom(ax, tops)
    ax.grid(axis="x", color="#F0F0F0", linewidth=0.5)
    cm.style(ax, "Concurrent users" if last_row else None, ylabel)


def mark_focus(ax, machine, clients, pos):
    key, c = FOCUS
    one = stats[(machine, key, 1)]["net_jt"]["mean"]
    at = stats[(machine, key, c)]["net_jt"]["mean"]
    ax.plot([c], [at], "o", ms=13, mfc="none", mec=cm.INK, mew=1.3, zorder=5)
    ax.annotate(
        f"{cm.LABEL[key]}, {c} users:\n{at:.2f} J / token, {one / at:.1f}x lower than 1 user",
        xy=(c, at), xytext=pos, textcoords="axes fraction", fontsize=8.5, color=cm.INK,
        ha="center", va="center",
        arrowprops=dict(arrowstyle="-", color=cm.INK, lw=0.8, shrinkA=2, shrinkB=7),
    )


def legend(fig):
    handles = [Line2D([], [], label=label, **cm.line_style(key)) for key, label in cm.MODELS]
    return fig.legend(handles=handles, loc="upper left", ncol=5, fontsize=9, handlelength=2.2,
                      columnspacing=1.4, bbox_to_anchor=(0.1, 0.925))


def build(cols, name, size, ttl, sub, cap, focus_pos=None):
    fig, axes = plt.subplots(3, len(cols), figsize=size)
    for r, (machine, clients) in enumerate(MACHINES):
        for k, (metric, ylabel) in enumerate(cols):
            draw(axes[r, k], machine, clients, metric, ylabel, r == 2)
            if r == 0:
                axes[r, k].set_title(ylabel.split(" (")[0].replace("\n", " "), fontsize=10.5, pad=8)
        if focus_pos:
            mark_focus(axes[r, 0], machine, clients, focus_pos[machine])
    fig.subplots_adjust(left=0.16, right=0.985, top=0.865, bottom=0.12, wspace=0.3, hspace=0.3)
    for r, (machine, _) in enumerate(MACHINES):
        box = axes[r, 0].get_position()
        fig.text(0.04, (box.y0 + box.y1) / 2, row_label(machine), rotation=90, ha="center",
                 va="center", fontsize=10.5, fontweight="bold", color=cm.INK)
    leg = legend(fig)
    cm.title(fig, ttl, sub)
    cm.caption(fig, cap)
    cm.legend_clear(fig, leg, list(axes.flat))
    cm.save(fig, name)


write_csv()
n4 = n4_text()
base_cap = (
    f"n = 5 passes per point, except {n4} (one pass excluded: its idle calibration ran straight after the smoke test).\n"
    "Error bars are 95% CI across passes (t distribution). 1 user is the one-at-a-time run.\n"
)

build(
    [ENERGY, TPS], "concurrency.png", (9.5, 10.5),
    "Energy and throughput against concurrent users (llama.cpp, full IFEval)",
    "Energy per token: lower is better. Throughput: higher is better. Each panel has its own scale from zero.",
    base_cap + "Throughput is all tokens generated divided by the run's wall time. Users are on a log2 axis. "
    "Ring: Qwen2.5 3B at 8 users.",
    focus_pos={"rtx8000": (0.62, 0.7), "orin-nano": (0.62, 0.7), "apple-m4": (0.6, 0.66)},
)
build(
    [P50, P90, TTFT], "concurrency_latency.png", (13, 10.5),
    "Latency against concurrent users (llama.cpp, full IFEval)",
    "Lower is better in every panel. Latency is per request. Each panel has its own scale from zero.",
    base_cap + "The Orin Llama 3.2 1B TTFT at 4 users has one outlier pass (200 ms against 126 to 128 ms) "
    "that did not reproduce in two reruns.",
)
