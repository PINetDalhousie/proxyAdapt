"""Log reading and plot style shared by the thesis figure scripts."""
import re
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
OUT = ROOT / "figures" / "thesis"
OUT.mkdir(parents=True, exist_ok=True)

T95 = {2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776, 6: 2.571, 7: 2.447}
NAN = float("nan")

TRIAL = re.compile(
    r"\(measure\) wall=([\d.]+)s J_raw=(-?[\d.]+) J_idle=(-?[\d.]+) J_net=(-?[\d.]+) in=(\d+) tok=(\d+) "
    r"ttft=([\d.]+)ms tok/s=([\d.]+)(?: ttft_p90=([\d.]+)ms lat_p50=([\d.]+)ms lat_p90=([\d.]+)ms)?(?: req/s=([\d.]+))?"
)
IDLE = re.compile(r"idle baseline: ([\d.]+) W")

MODELS = [
    ("qwen2.5-0.5b-instruct-q4_k_m", "Qwen2.5 0.5B"),
    ("qwen2.5-1.5b-instruct-q4_k_m", "Qwen2.5 1.5B"),
    ("qwen2.5-3b-instruct-q4_k_m", "Qwen2.5 3B"),
    ("Llama-3.2-1B-Instruct-Q4_K_M", "Llama 3.2 1B"),
    ("Llama-3.2-3B-Instruct-Q4_K_M", "Llama 3.2 3B"),
]
LABEL = dict(MODELS)
COLOR = {
    "qwen2.5-0.5b-instruct-q4_k_m": "#6BAED6",
    "qwen2.5-1.5b-instruct-q4_k_m": "#2171B5",
    "qwen2.5-3b-instruct-q4_k_m": "#08306B",
    "Llama-3.2-1B-Instruct-Q4_K_M": "#F16913",
    "Llama-3.2-3B-Instruct-Q4_K_M": "#8C2D04",
}


def is_llama(key):
    return key.startswith("Llama")


def line_style(key):
    if is_llama(key):
        return dict(color=COLOR[key], marker="s", ls="--", ms=3.8, lw=1.2)
    return dict(color=COLOR[key], marker="o", ls="-", ms=4.5, lw=1.2)


MACHINES = {
    "orin-nano": "Jetson Orin Nano Super",
    "apple-m4": "Apple M4 Pro",
    "rtx8000": "Quadro RTX 8000",
}
MACHINE_COLOR = {"orin-nano": "#009E73", "apple-m4": "#CC79A7", "rtx8000": "#0072B2"}

# power knob of each machine, lowest to highest
KNOBS = {
    "orin-nano": [("pm-15w", "15 W"), ("pm-25w", "25 W"), ("pm-maxn-super", "MAXN SUPER")],
    "apple-m4": [("pm-low", "Low Power"), ("pm-auto", "Automatic"), ("pm-high", "High Power")],
    "rtx8000": [("pl-100", "100 W"), ("pl-150", "150 W"), ("pl-200", "200 W"), ("clk-default", "260 W")],
}
DEFAULT_KNOB = {"orin-nano": "pm-25w", "apple-m4": "pm-high", "rtx8000": "clk-default"}
CLOCKS = [300, 450, 600, 750, 900, 1050, 1200, 1350, 1500, 1800, 2100]

# idle baseline over 1.25x the other passes while raw J/token matches them, so only the idle subtraction is off
EXCLUDE = {
    "rtx8000/llamacpp_ifeval/Llama-3.2-1B-Instruct-Q4_K_M__clk-1050-soc3__n541.log",
    "rtx8000/llamacpp_ifeval-c2/Llama-3.2-1B-Instruct-Q4_K_M__clk-default-soc__n1.log",
    "rtx8000/llamacpp_ifeval-c16/Llama-3.2-1B-Instruct-Q4_K_M__clk-default-soc__n1.log",
    "rtx8000/llamacpp_ifeval-c64/Llama-3.2-1B-Instruct-Q4_K_M__clk-default-soc__n1.log",
}

INK = "#222222"
MUTED = "#8A8A8A"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 9,
    "axes.labelsize": 9,
    "axes.titlesize": 9,
    "legend.fontsize": 8.5,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "axes.labelweight": "normal",
    "axes.titleweight": "bold",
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
    "legend.frameon": False,
})


def pct(xs, q):
    return statistics.quantiles(xs, n=100, method="inclusive")[q - 1]


def pass_stats(path):
    rows = [m for m in TRIAL.finditer(path.read_text())]
    if not rows:
        return None
    wall = [float(m[1]) for m in rows]
    raw = sum(float(m[2]) for m in rows)
    net = sum(float(m[4]) for m in rows)
    tok = sum(int(m[6]) for m in rows)
    ttft = [float(m[7]) for m in rows]
    idle = IDLE.search(path.read_text())
    s = {
        "path": path,
        "trials": len(rows),
        "net_jt": net / tok,
        "raw_jt": raw / tok,
        "tps": statistics.mean(float(m[8]) for m in rows),
        "agg_tps": tok / sum(wall),
        "power_raw": raw / sum(wall),
        "power_net": net / sum(wall),
        "idle_w": float(idle[1]) if idle else NAN,
        "tokens": tok,
    }
    if rows[0][9] is None:
        s |= {
            "lat_p50": statistics.median(wall), "lat_p90": pct(wall, 90),
            "ttft_mean": statistics.mean(ttft), "ttft_p50": statistics.median(ttft), "ttft_p90": pct(ttft, 90),
            "reqs": NAN,
        }
    else:
        m = rows[0]
        s |= {
            "lat_p50": float(m[10]) / 1000, "lat_p90": float(m[11]) / 1000,
            "ttft_mean": float(m[7]), "ttft_p50": NAN, "ttft_p90": float(m[9]),
            "reqs": float(m[12]) if m[12] else NAN,
        }
    return s


def exp_dir(machine, clients=1):
    return DATA / machine / ("llamacpp_ifeval" if clients == 1 else f"llamacpp_ifeval-c{clients}")


def runs(machine, model, knob, clients=1):
    """All passes of one configuration. RTX logs carry -socN (one user) or -soc[-rN] (pools)."""
    d = exp_dir(machine, clients)
    n = "n541" if clients == 1 else "n1"
    tail = r"-soc(?:\d+|-r\d+)?" if machine == "rtx8000" else r"(?:-r\d+)?"
    pat = re.compile(rf"{re.escape(model)}__{re.escape(knob)}{tail}__{n}\.log$")
    out = []
    for p in sorted(d.glob(f"*__{n}.log")):
        if pat.match(p.name) and f"{machine}/{d.name}/{p.name}" not in EXCLUDE:
            if s := pass_stats(p):
                out.append(s)
    return out


def summ(passes, key):
    xs = [p[key] for p in passes if p[key] == p[key]]
    n = len(xs)
    if n == 0:
        return {"mean": NAN, "ci": NAN, "sd": NAN, "n": 0}
    if n == 1:
        return {"mean": xs[0], "ci": NAN, "sd": NAN, "n": 1}
    sd = statistics.stdev(xs)
    return {"mean": statistics.mean(xs), "ci": T95[n] * sd / n ** 0.5, "sd": sd, "n": n}


def nz(x):
    return 0.0 if x != x else x


def style(ax, xlabel=None, ylabel=None, nbins=5):
    if xlabel:
        ax.set_xlabel(xlabel)
    if ylabel:
        ax.set_ylabel(ylabel)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=nbins, min_n_ticks=4))
    ax.tick_params(length=2.5, labelsize=9)


def headroom(ax, tops, frac=1.18):
    top = max([t for t in tops if t == t] or [1])
    ax.set_ylim(0, top * frac)


def legend_clear(fig, leg, axes):
    fig.canvas.draw()
    lb = leg.get_window_extent()
    for a in axes:
        assert not lb.overlaps(a.get_window_extent()), "legend over a panel"
        assert not lb.overlaps(a.title.get_window_extent()), "legend over a title"


def save(fig, name):
    fig.savefig(OUT / name, dpi=300)
    plt.close(fig)


FIG_W = 6.0
RING_MS = 8


def model_handles(extra=()):
    qwen = [Line2D([], [], label=LABEL[k], **line_style(k)) for k, _ in MODELS if not is_llama(k)]
    llama = [Line2D([], [], label=LABEL[k], **line_style(k)) for k, _ in MODELS if is_llama(k)]
    gap = Line2D([], [], color="none", label=" ")
    return qwen + [gap] + llama + list(extra)


def bar_handles():
    qwen = [Patch(facecolor=COLOR[k], edgecolor=INK, linewidth=0.35, label=LABEL[k]) for k, _ in MODELS if not is_llama(k)]
    llama = [Patch(facecolor=COLOR[k], edgecolor=INK, linewidth=0.35, label=LABEL[k]) for k, _ in MODELS if is_llama(k)]
    return qwen + [Patch(facecolor="none", label=" ")] + llama


def shared_legend(fig, handles, ncol, y=0.995):
    return fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, y), ncol=ncol,
                      handlelength=1.3, columnspacing=0.9, handletextpad=0.4, borderaxespad=0)


def panel_title(ax, letter, text):
    ax.set_title(f"({letter}) {text}", loc="left", fontsize=9, fontweight="bold", pad=4)


def ci_band(ax, x, y, e, color):
    lo = [a - b for a, b in zip(y, e)]
    hi = [a + b for a, b in zip(y, e)]
    ax.fill_between(x, lo, hi, color=color, alpha=0.18, lw=0, zorder=1)


def ring(ax, x, y):
    ax.plot([x], [y], marker="o", ms=RING_MS, mfc="none", mec="black", mew=1.1, ls="none", zorder=6, clip_on=False)


def callout(ax, xy, text, at, ha="left", va="top", below=False, relpos=None):
    anchor = relpos or (0.0 if ha == "left" else 1.0 if ha == "right" else 0.5, 1.0 if below else 0.0)
    ax.annotate(text, xy=xy, xytext=at, textcoords="axes fraction", fontsize=8.5, color=INK, ha=ha, va=va, linespacing=1.15,
                arrowprops=dict(arrowstyle="-", color=INK, lw=0.7, shrinkA=1, shrinkB=5, relpos=anchor), zorder=7)


def finish(fig, axes, leg, name, **margins):
    fig.subplots_adjust(**margins)
    legend_clear(fig, leg, list(axes))
    save(fig, name)


SIZE_LABELS = ["0.5", "1.5", "3", "1", "3"]


def family_labels(ax, xs):
    ax.set_xticks(xs)
    ax.set_xticklabels(SIZE_LABELS)
    tr = ax.get_xaxis_transform()
    for part, name in ((xs[:3], "Qwen2.5"), (xs[3:], "Llama 3.2")):
        ax.text(sum(part) / len(part), -0.15, name, transform=tr, ha="center", va="top", fontsize=9)
