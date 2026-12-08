"""Open-loop rate sweep: p90 time to first token against offered rate, for two models on each machine.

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

fig, axes = plt.subplots(1, 3, figsize=(common.FIG_W, 2.8))
ORDER = sorted(MODELS, key=lambda k: common.is_llama(k))

for ax, mach, letter in zip(axes, common.MACHINES, "abc"):
    top_rate = 0
    for key in ORDER:
        rows = data[(mach, key)]
        x = list(rows)
        top_rate = max(top_rate, max(x))
        best = sustained(rows)
        t = [rows[r]["ttft_p90"]["mean"] / 1000 for r in x]
        err = [rows[r]["ttft_p90"]["ci"] / 1000 for r in x]
        ax.plot(x, t, **common.line_style(key), zorder=3)
        ax.fill_between(x, [max(a - b, 0.02) for a, b in zip(t, err)], [a + b for a, b in zip(t, err)],
                        color=common.COLOR[key], alpha=0.18, lw=0, zorder=1)
        for r in x:
            ok = rows[r]["ok"]
            if ok == PASSES and r == best:
                star = dict(mfc=common.COLOR[key], mec="black")
            elif 0 < ok < PASSES:
                star = dict(mfc="white", mec=common.COLOR[key])
            else:
                continue
            ax.plot(r, rows[r]["ttft_p90"]["mean"] / 1000, marker="*", ms=12, mew=1.1, ls="none", zorder=6, **star)

    ax.axhline(LIMIT_MS / 1000, color=common.INK, ls="--", lw=0.9, zorder=2)
    ax.text(0.03, LIMIT_MS / 1000 * 1.2, "2 s target", transform=ax.get_yaxis_transform(), ha="left", va="bottom",
            fontsize=8.5, color=common.INK)
    common.style(ax, "Offered rate (req/s)", "p90 time to first\ntoken (s, log scale)" if letter == "a" else None)
    ax.set_yscale("log")
    ax.set_ylim(0.05, 150)
    ax.yaxis.set_major_locator(FixedLocator([0.1, 1, 10, 100]))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.set_xlim(0, top_rate * 1.08)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
    ax.grid(axis="x", color="#F0F0F0", linewidth=0.5)
    common.panel_title(ax, letter, common.MACHINES[mach])

handles = [Line2D([], [], label=common.LABEL[k], **common.line_style(k)) for k in ORDER]
handles += [
    Line2D([], [], marker="*", ms=11, ls="none", mfc="#BBBBBB", mec="black", label="highest sustained rate"),
    Line2D([], [], marker="*", ms=11, ls="none", mfc="white", mec="#555555", label="only some passes met 2 s"),
]
leg = common.shared_legend(fig, handles, 4)
common.finish(fig, axes, leg, "open_loop.png", left=0.105, right=0.985, top=0.83, bottom=0.17, wspace=0.28)

print(f"{'model':<14}{'machine':<24}{'sustained':>10}{'ceiling':>9}{'net J/tok':>11}")
for (mach, key), rows in data.items():
    s = sustained(rows)
    c = ceiling(rows)
    print(f"{common.LABEL[key]:<14}{common.MACHINES[mach]:<24}{s:>10}{rows[c]['reqs']['mean']:>9.3f}"
          f"{rows[s]['net_jt']['mean']:>11.4f}")
