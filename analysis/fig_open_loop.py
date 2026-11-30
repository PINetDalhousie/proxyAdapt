"""Open-loop rate sweep: p90 TTFT, achieved rate and energy per token against offered rate.

usage: uv run --with matplotlib python analysis/fig_open_loop.py
"""
import csv
import re

import common
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter, MaxNLocator, NullLocator

LABEL = {"orin-nano": "pm-25w", "rtx8000": "clk-default-soc", "apple-m4": "pm-high"}
MODELS = ["Llama-3.2-1B-Instruct-Q4_K_M", "qwen2.5-3b-instruct-q4_k_m"]
PASSES = 5
LIMIT_MS = 2000

COLS = [("reqs", "reqs"), ("ttft_p90", "ttft_p90_ms"), ("lat_p50", "lat_p50_s"), ("net_jt", "net_jt")]


def load(machine, model):
    d = common.DATA / machine / "llamacpp_ifeval541-open"
    pat = re.compile(rf"{re.escape(model)}__{LABEL[machine]}(?:-r\d+)?-rate([\d.]+)__n1\.log$")
    by_rate = {}
    for p in sorted(d.glob("*__n1.log")):
        if m := pat.match(p.name):
            s = common.pass_stats(p)
            assert s and s["reqs"] == s["reqs"], p.name
            by_rate.setdefault(float(m[1]), []).append(s)
    assert len(by_rate) == 6, (machine, model, sorted(by_rate))
    for rate, ps in by_rate.items():
        assert len(ps) == PASSES, (machine, model, rate, len(ps))
    return dict(sorted(by_rate.items()))


def point(passes):
    row = {k: common.summ(passes, k) for k, _ in COLS}
    row["ok"] = sum(p["ttft_p90"] <= LIMIT_MS for p in passes)
    return row


data = {}
for mach in common.MACHINES:
    for key in MODELS:
        data[(mach, key)] = {r: point(ps) for r, ps in load(mach, key).items()}


def sustained(rows):
    good = [r for r, v in rows.items() if v["ok"] == PASSES]
    return max(good) if good else None


def ceiling(rows):
    return max(rows, key=lambda r: rows[r]["reqs"]["mean"])


with open(common.OUT / "open_loop.csv", "w", newline="") as f:
    w = csv.writer(f)
    head = ["machine", "model", "offered", "passes", "passes_under_2s"]
    for _, name in COLS:
        head += [f"{name}_mean", f"{name}_ci95"]
    w.writerow(head)
    for (mach, key), rows in data.items():
        for r, v in rows.items():
            line = [mach, common.LABEL[key], r, PASSES, v["ok"]]
            for k, _ in COLS:
                line += [f"{v[k]['mean']:.6g}", f"{v[k]['ci']:.3g}"]
            w.writerow(line)

fig, axes = plt.subplots(2, 3, figsize=(13, 8.6))
fig.subplots_adjust(left=0.065, right=0.99, top=0.84, bottom=0.15, wspace=0.27, hspace=0.45)
partial = []

for row, key in enumerate(MODELS):
    top_rate = max(r for m in common.MACHINES for r in data[(m, key)])
    lim = top_rate * 1.1
    ax_a, ax_b, ax_c = axes[row]
    top_net = 0
    top_ach = 0
    for mach in common.MACHINES:
        rows = data[(mach, key)]
        col = common.MACHINE_COLOR[mach]
        x = list(rows)
        best = sustained(rows)
        top = ceiling(rows)

        t = [rows[r]["ttft_p90"]["mean"] / 1000 for r in x]
        err = [rows[r]["ttft_p90"]["ci"] / 1000 for r in x]
        low = [min(e, v * 0.9) for e, v in zip(err, t)]
        ax_a.errorbar(x, t, yerr=[low, err], color=col, marker="o", ms=4.5, lw=1.6, capsize=2.5, elinewidth=1)

        ach = [rows[r]["reqs"]["mean"] for r in x]
        ach_ci = [rows[r]["reqs"]["ci"] for r in x]
        ax_b.errorbar(x, ach, yerr=ach_ci, color=col, marker="o", ms=4.5, lw=1.6, capsize=2.5, elinewidth=1)
        ax_b.plot(top, rows[top]["reqs"]["mean"], marker="D", ms=9, mfc=col, mec="black", mew=1.2, ls="none", zorder=5)

        net = [rows[r]["net_jt"]["mean"] for r in x]
        net_ci = [rows[r]["net_jt"]["ci"] for r in x]
        ax_c.errorbar(ach, net, yerr=net_ci, color=col, marker="o", ms=4.5, lw=1.6, capsize=2.5, elinewidth=1)
        top_net = max([top_net] + [a + b for a, b in zip(net, net_ci)])
        top_ach = max([top_ach] + ach)

        for r in x:
            ok = rows[r]["ok"]
            if ok == PASSES and r == best:
                star = dict(mfc=col, mec="black")
            elif 0 < ok < PASSES:
                star = dict(mfc="white", mec=col)
                partial.append(f"{common.LABEL[key]} on the {common.MACHINES[mach]} at {r} req/s: {ok} of {PASSES}")
            else:
                continue
            kw = dict(marker="*", ms=15, mew=1.3, ls="none", zorder=6) | star
            ax_a.plot(r, rows[r]["ttft_p90"]["mean"] / 1000, **kw)
            ax_c.plot(rows[r]["reqs"]["mean"], rows[r]["net_jt"]["mean"], **kw)

    ax_a.axhline(LIMIT_MS / 1000, color=common.INK, ls="--", lw=1.1)
    ax_a.text(0.98, LIMIT_MS / 1000 * 1.15, "2 s target", transform=ax_a.get_yaxis_transform(),
              ha="right", va="bottom", fontsize=8.5, color=common.INK)
    common.style(ax_a, "Offered rate (req/s)", "p90 time to first token (s, log axis)")
    ax_a.set_yscale("log")
    ax_a.set_ylim(0.05, 150)
    ax_a.yaxis.set_major_locator(FixedLocator([0.1, 1, 10, 100]))
    ax_a.yaxis.set_minor_locator(NullLocator())
    ax_a.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax_a.set_xlim(0, lim)
    ax_a.xaxis.set_major_locator(MaxNLocator(nbins=5))

    ax_b.plot([0, lim], [0, lim], color="#BBBBBB", lw=1.2, zorder=1)
    ax_b.set_xlim(0, lim)
    ax_b.set_ylim(0, lim)
    ax_b.xaxis.set_major_locator(MaxNLocator(nbins=5))
    common.style(ax_b, "Offered rate (req/s)", "Achieved rate (req/s)")

    ax_c.set_xlim(0, top_ach * 1.18)
    ax_c.xaxis.set_major_locator(MaxNLocator(nbins=5))
    common.headroom(ax_c, [top_net])
    common.style(ax_c, "Achieved rate (req/s)", "Energy per token,\nnet of idle (J / token)")

    name = common.LABEL[key]
    for ax, letter, what in zip(axes[row], "abc" if row == 0 else "def", ["p90 TTFT", "achieved rate", "energy per token (net of idle)"]):
        ax.set_title(f"({letter}) {name}: {what}", loc="left", fontsize=10.5)

handles = [Line2D([], [], color=common.MACHINE_COLOR[m], marker="o", ms=5, lw=1.6, label=n)
           for m, n in common.MACHINES.items()]
handles += [
    Line2D([], [], marker="*", ms=13, ls="none", mfc="#BBBBBB", mec="black", label="highest sustained rate"),
    Line2D([], [], marker="*", ms=13, ls="none", mfc="white", mec="#555555", label="only some passes under 2 s"),
    Line2D([], [], marker="D", ms=8, ls="none", mfc="#BBBBBB", mec="black", label="highest achieved rate"),
    Line2D([], [], color="#BBBBBB", lw=1.2, label="achieved = offered"),
]
leg = fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.935), ncol=7,
                 fontsize=9.5, columnspacing=1.6, handletextpad=0.5)

common.title(fig, "Open-loop load: p90 time to first token, achieved rate and energy per token",
             "Poisson arrivals at 0.25 to 1.1 times each machine's closed-loop rate with all slots busy (8 users on the Orin and Mac, "
             "32 on the RTX 8000), llama.cpp Q4_K_M, 541 IFEval prompts per run")
cap = (f"n = 5 passes per point; markers are means and bars are 95% CI across passes. A rate is sustained when the "
       f"p90 time to first token is 2 s or less in all 5 passes.\n"
       "Stars mark the highest sustained rate (panels a, c, d and f); diamonds mark the highest mean achieved rate. "
       "Slots: 8 on the Orin and Mac, 32 on the RTX 8000.")
if partial:
    cap += "\nHollow star, only some passes under 2 s: " + "; ".join(partial) + "."
common.caption(fig, cap)

common.legend_clear(fig, leg, axes.flat)
common.save(fig, "open_loop.png")

print(f"{'model':<14}{'machine':<24}{'sustained':>10}{'ceiling':>9}{'net J/tok':>11}")
for (mach, key), rows in data.items():
    s = sustained(rows)
    c = ceiling(rows)
    print(f"{common.LABEL[key]:<14}{common.MACHINES[mach]:<24}{s:>10}{rows[c]['reqs']['mean']:>9.3f}"
          f"{rows[s]['net_jt']['mean']:>11.4f}")
