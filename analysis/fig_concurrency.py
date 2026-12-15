"""Energy per token, throughput and median latency against the number of users, one figure each, a panel per machine."""
import csv
import math

import common as cm

MACHINES = [
    ("orin-nano", [1, 2, 4, 8, 16]),
    ("apple-m4", [1, 2, 4, 8]),
    ("rtx8000", [1, 2, 4, 8, 16, 32, 64, 128]),
]
METRICS = ["net_jt", "raw_jt", "agg_tps", "lat_p50", "lat_p90", "ttft_mean", "power_raw"]
FOCUS = ("qwen2.5-3b-instruct-q4_k_m", 8)

PANELS = ["(a) Jetson Orin Nano Super", "(b) Apple M4 Pro", "(c) Quadro RTX 8000"]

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




def draw(ax, machine, clients, metric, letter_title, room, xlabel):
    tops = []
    for key, _ in cm.MODELS:
        y = [stats[(machine, key, c)][metric]["mean"] for c in clients]
        e = [cm.nz(stats[(machine, key, c)][metric]["ci"]) for c in clients]
        ax.plot(clients, y, **cm.line_style(key))
        cm.ci_band(ax, clients, y, e, cm.COLOR[key])
        tops += [a + b for a, b in zip(y, e)]
    ax.set_xscale("log", base=2)
    ax.set_xticks(clients)
    ax.set_xticklabels([str(c) for c in clients])
    ax.minorticks_off()
    ax.set_xlim(0.85, max(clients) * 1.2)
    ax.grid(axis="x", color="#F0F0F0", linewidth=0.5)
    cm.headroom(ax, tops, room)
    cm.style(ax, xlabel)
    ax.set_title(letter_title, loc="left", fontsize=9, fontweight="bold", pad=4)


def mark_focus(ax, machine, base):
    key, c = FOCUS
    y = stats[(machine, key, c)]["net_jt"]["mean"]
    one = stats[(machine, key, 1)]["net_jt"]["mean"]
    cm.ring(ax, c, y)
    (x0, x1), (y0, y1) = ax.get_xlim(), ax.get_ylim()
    fx = (math.log2(c) - math.log2(x0)) / (math.log2(x1) - math.log2(x0))
    fy = (y - y0) / (y1 - y0)
    right = fx > 0.7
    cm.callout(ax, (c, y), f"{y:.3g} J/token,\n{one / y:.1f}x below {base}", (0.98 if right else max(fx, 0.34), max(fy + 0.38, 0.62)),
               ha="right" if right else "center", va="bottom", relpos=(1.0 if right else 0.5, 0.0))


def build(metric, ylabel, name, focus=False, xlabel="Concurrent users"):
    fig, axes = cm.plt.subplots(1, 3, figsize=(cm.FIG_W, 2.8), gridspec_kw={"width_ratios": [1, 0.9, 1.3]})
    for ax, (machine, clients), ttl in zip(axes, MACHINES, PANELS):
        draw(ax, machine, clients, metric, ttl, 1.4 if focus else 1.12, xlabel)
        if focus:
            mark_focus(ax, machine, "batch 1" if xlabel == "Batch Size" else "1 user")
    axes[0].set_ylabel(ylabel)
    leg = cm.shared_legend(fig, cm.model_handles(), 6)
    cm.finish(fig, axes, leg, name, left=0.115, right=0.985, top=0.83, bottom=0.16, wspace=0.3)


write_csv()
build("net_jt", "Energy per token,\nnet of idle (J/token)", "concurrency.png", focus=True, xlabel="Batch Size")
build("agg_tps", "Throughput (tokens/s)", "concurrency_throughput.png")
build("lat_p50", "Median request\nlatency (s)", "concurrency_latency.png", xlabel="Batch Size")
