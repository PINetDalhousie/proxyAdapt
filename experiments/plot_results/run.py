"""Read 03_zeus_*.log files and produce paper-style matplotlib figures.

Parses the multi-trial summary blocks plus the per-channel mJ breakdowns.
Produces four figures mirroring DynamoLLM (HPCA 2025) style:

  Fig A - J/tok across 4 variants, grouped by power mode (Auto/LPM/HPM)
  Fig B - J/tok across 4 variants, grouped by model (0.5B / 1.5B / Llama-1B)
  Fig C - per-channel mJ stacked bar for batch_cache, per power mode
  Fig D - wall time per variant, grouped by power mode

PNG figures land in figures/<experiment>/ at 300 dpi.
"""

from __future__ import annotations

import pathlib
import re

import matplotlib.pyplot as plt
import numpy as np

HERE = pathlib.Path(__file__).parent
ROOT = HERE.parent.parent                 # repo root
DATA = ROOT / "data"
FIGS_GPU = ROOT / "figures" / "gpu_sweep"
FIGS_TTFT = ROOT / "figures" / "gpu_ttft_tpot"
FIGS_ACC = ROOT / "figures" / "plot_results"
for d in (FIGS_GPU, FIGS_TTFT, FIGS_ACC):
    d.mkdir(parents=True, exist_ok=True)

VARIANTS = ["single", "batch_cache", "batch_no_cache", "seqs1"]

VARIANT_HDR_RE = re.compile(r"={5,}\s*variant:\s*(?P<name>\S+)\s*={5,}")
WALL_RE = re.compile(r"wall:\s+([\d.]+)\s*\+/-\s*([\d.]+)\s*s")
ENERGY_RE = re.compile(r"energy:\s+([\d.]+)\s*\+/-\s*([\d.]+)\s*J")
TPS_RE = re.compile(r"tok/s:\s+([\d.]+)\s*\+/-\s*([\d.]+)")
JPT_RE = re.compile(r"J/tok:\s+([\d.]+)\s*\+/-\s*([\d.]+)")
JPT_NET_RE = re.compile(r"J/tok \(net\):\s+([\d.]+)\s*\+/-\s*([\d.]+)")
JPT_RAW_RE = re.compile(r"J/tok \(raw\):\s+([\d.]+)\s*\+/-\s*([\d.]+)")
TTFT_RE = re.compile(r"TTFT:\s+([\d.]+)\s*ms")
TPOT_RE = re.compile(r"TPOT:\s+([\d.]+)\s*\+/-\s*([\d.]+)\s*ms")

BREAKDOWN_RE = re.compile(
    r"\| DRAM\s+(?P<dram>\d+).*?"
    r"\| GPU\s+(?P<gpu>\d+).*?"
    r"\| GPU SRAM\s+(?P<gpu_sram>\d+).*?"
    r"\| ANE\s+(?P<ane>\d+).*?"
    r"\| CPU total\s+(?P<cpu>\d+)",
    re.DOTALL,
)


def parse_log(path: pathlib.Path) -> dict:
    """Return {variant: {wall, wall_sd, e, e_sd, tps, tps_sd, jpt, jpt_sd, plus breakdown}}."""
    text = path.read_text()
    matches = list(VARIANT_HDR_RE.finditer(text))
    out = {}
    for i, m in enumerate(matches):
        start = m.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        blk = text[start:end]
        name = m.group("name")
        d = {}
        for key, rx in (("wall", WALL_RE), ("e", ENERGY_RE), ("tps", TPS_RE), ("jpt", JPT_RE)):
            mm = rx.search(blk)
            if mm:
                d[key] = float(mm.group(1))
                d[f"{key}_sd"] = float(mm.group(2))
        mm = JPT_NET_RE.search(blk)
        if mm:
            d["jpt"] = float(mm.group(1))
            d["jpt_sd"] = float(mm.group(2))
            d["jpt_net"] = float(mm.group(1))
            d["jpt_net_sd"] = float(mm.group(2))
        mm = JPT_RAW_RE.search(blk)
        if mm:
            d["jpt_raw"] = float(mm.group(1))
            d["jpt_raw_sd"] = float(mm.group(2))
        mm = TTFT_RE.search(blk)
        if mm:
            d["ttft"] = float(mm.group(1))
        mm = TPOT_RE.search(blk)
        if mm:
            d["tpot"] = float(mm.group(1))
            d["tpot_sd"] = float(mm.group(2))
        b = BREAKDOWN_RE.search(blk)
        if b:
            d.update({k: int(v) for k, v in b.groupdict().items()})
        if d:
            out[name] = d
    return out


def fmt_axes(ax, ylab):
    ax.set_ylabel(ylab)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def place_legend(ax, ncol):
    """Legend goes ABOVE the axes, never inside.

    Inside-the-axes legends collided with bars and with error-bar whiskers, and a
    frameless legend over a same-coloured bar made its swatch invisible. Putting it
    outside the data area removes the failure mode instead of tuning around it.
    """
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.01, 1, 0.15), mode="expand",
              ncol=ncol, frameon=False, borderaxespad=0, handlelength=1.4,
              columnspacing=1.4, fontsize=9)


def headroom(ax, tops):
    """Scale the y-axis from zero with room above the tallest bar INCLUDING its
    error bar, so whiskers are never clipped or crowded."""
    top = max([t for t in tops if t is not None and not np.isnan(t)] or [1])
    ax.set_ylim(0, top * 1.18)


def grouped_bar(ax, x_labels, series, ylab, title, legend_loc="upper left"):
    """series = {label: (values, errors)}, one bar per label per x position."""
    n_series = len(series)
    n_x = len(x_labels)
    bar_w = 0.8 / n_series
    x = np.arange(n_x)
    for i, (label, (vals, errs)) in enumerate(series.items()):
        offset = (i - (n_series - 1) / 2) * bar_w
        ax.bar(x + offset, vals, bar_w, yerr=errs, label=label, capsize=3)
    ax.set_xticks(x)
    ax.set_xticklabels(x_labels)
    # title sits above the legend, which itself sits above the axes
    ax.set_title(title, pad=28)
    fmt_axes(ax, ylab)
    tops = [(v or 0) + (e or 0) for vals, errs in series.values() for v, e in zip(vals, errs)]
    headroom(ax, tops)
    place_legend(ax, n_series)


def fig_a_jpt_by_powermode(data, out):
    """J/tok across 4 variants, grouped by power mode."""
    mode_files = {
        "Auto": "qwen-0.5b_pm-auto.log",
        "LPM": "qwen-0.5b_pm-low.log",
        "HPM": "qwen-0.5b_pm-high.log",
    }
    series = {}
    for mode, fname in mode_files.items():
        if fname not in data:
            continue
        d = data[fname]
        vals = [d.get(v, {}).get("jpt", np.nan) for v in VARIANTS]
        errs = [d.get(v, {}).get("jpt_sd", 0) for v in VARIANTS]
        series[mode] = (vals, errs)
    fig, ax = plt.subplots(figsize=(7, 4))
    grouped_bar(ax, VARIANTS, series, "J/tok", "Energy per token across power modes (Qwen-0.5B)")
    fig.tight_layout()
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print(f"  wrote {out.name}")


def fig_b_jpt_by_model(data, out):
    """J/tok across 4 variants, grouped by model. Uses Auto-mode logs."""
    model_files = {
        "Qwen-0.5B": "qwen-0.5b_pm-auto.log",
        "Qwen-1.5B": "qwen-1.5b_pm-auto.log",
        "Llama-3.2-1B": "llama-1b_pm-auto.log",
    }
    series = {}
    for label, fname in model_files.items():
        if fname not in data:
            continue
        d = data[fname]
        vals = [d.get(v, {}).get("jpt", np.nan) for v in VARIANTS]
        errs = [d.get(v, {}).get("jpt_sd", 0) for v in VARIANTS]
        series[label] = (vals, errs)
    fig, ax = plt.subplots(figsize=(7, 4))
    grouped_bar(ax, VARIANTS, series, "J/tok", "Energy per token across models (Auto power mode)")
    fig.tight_layout()
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print(f"  wrote {out.name}")


def fig_c_breakdown_stacked(data, out):
    """Stacked per-channel mJ breakdown for batch_cache, per power mode."""
    mode_files = {
        "Auto": "qwen-0.5b_pm-auto.log",
        "LPM": "qwen-0.5b_pm-low.log",
        "HPM": "qwen-0.5b_pm-high.log",
    }
    channels = ["dram", "gpu", "gpu_sram", "ane", "cpu"]
    channel_labels = ["DRAM", "GPU", "GPU SRAM", "ANE", "CPU total"]
    modes_present = []
    chan_vals = {c: [] for c in channels}
    for mode, fname in mode_files.items():
        if fname not in data:
            continue
        bd = data[fname].get("batch_cache", {})
        if not bd:
            continue
        modes_present.append(mode)
        for c in channels:
            chan_vals[c].append(bd.get(c, 0))

    fig, ax = plt.subplots(figsize=(6, 4))
    x = np.arange(len(modes_present))
    bottom = np.zeros(len(modes_present))
    for c, label in zip(channels, channel_labels):
        vals = np.array(chan_vals[c])
        if vals.sum() == 0:
            continue
        ax.bar(x, vals, bottom=bottom, label=label)
        bottom += vals
    ax.set_xticks(x)
    ax.set_xticklabels(modes_present)
    ax.set_title("Energy breakdown per channel (batch_cache, Qwen-0.5B)", pad=28)
    fmt_axes(ax, "Energy (mJ)")
    headroom(ax, [bottom.max() if len(bottom) else 1])
    place_legend(ax, 3)
    fig.tight_layout()
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print(f"  wrote {out.name}")




def fig_e_acc_vs_jpt(data, out):
    """Accuracy vs J/tok scatter, one point per model. Uses batch_cache as the canonical workload."""
    # Hardcoded from eval_results/* arc_easy --limit 100 runs:
    acc = {
        "Qwen-0.5B": (0.58, 0.0496),
        "Llama-3.2-1B": (0.65, 0.0479),
        "Qwen-1.5B": (0.72, 0.0451),
    }
    files = {
        "Qwen-0.5B": "qwen-0.5b_pm-auto.log",
        "Llama-3.2-1B": "llama-1b_pm-auto.log",
        "Qwen-1.5B": "qwen-1.5b_pm-auto.log",
    }
    fig, ax = plt.subplots(figsize=(6, 4.5))
    for model, (a, a_sd) in acc.items():
        f = files[model]
        if f not in data or "batch_cache" not in data[f]:
            continue
        jpt = data[f]["batch_cache"]["jpt"]
        jpt_sd = data[f]["batch_cache"]["jpt_sd"]
        ax.errorbar(jpt, a, xerr=jpt_sd, yerr=a_sd, fmt="o", markersize=10, capsize=4)
        ax.annotate(model, (jpt, a), xytext=(10, 5), textcoords="offset points")
    ax.set_xlabel("Energy per token (J/tok), batch_cache variant")
    ax.set_ylabel("Accuracy (arc_easy, 100 samples)")
    ax.set_title("Accuracy vs energy: smaller-model tradeoff")
    fmt_axes(ax, "Accuracy (arc_easy)")
    fig.tight_layout()
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print(f"  wrote {out.name}")


def fig_f_ttft_tpot(data, out_ttft, out_tpot):
    """Legacy combined chart kept for backward compatibility. Per-model splits below are cleaner."""
    v2_files = sorted([k for k in data if k.startswith("ttft__")])
    if not v2_files:
        print("  no ttft logs found - skipping TTFT/TPOT figures")
        return
    labels = [k.replace("ttft__", "").replace(".log", "") for k in v2_files]
    ttft_series = {l: ([data[k].get(v, {}).get("ttft", np.nan) for v in VARIANTS], [0]*len(VARIANTS))
                   for l, k in zip(labels, v2_files)}
    tpot_series = {l: ([data[k].get(v, {}).get("tpot", np.nan) for v in VARIANTS],
                       [data[k].get(v, {}).get("tpot_sd", 0) for v in VARIANTS])
                   for l, k in zip(labels, v2_files)}
    fig, ax = plt.subplots(figsize=(7, 4))
    grouped_bar(ax, VARIANTS, ttft_series, "TTFT (ms)", "Time to first token")
    fig.tight_layout()
    fig.savefig(out_ttft, dpi=300)
    plt.close(fig)
    print(f"  wrote {out_ttft.name}")
    fig, ax = plt.subplots(figsize=(7, 4))
    grouped_bar(ax, VARIANTS, tpot_series, "TPOT (ms)", "Time per output token")
    fig.tight_layout()
    fig.savefig(out_tpot, dpi=300)
    plt.close(fig)
    print(f"  wrote {out_tpot.name}")


def fig_ttft_tpot_per_model(data, model_tag, label, out_ttft, out_tpot):
    """TTFT and TPOT for a single model, 3 bars per variant (Auto/LPM/HPM)."""
    mode_files = {
        "Auto": f"ttft__{model_tag}_pm-auto.log",
        "LPM":  f"ttft__{model_tag}_pm-low.log",
        "HPM":  f"ttft__{model_tag}_pm-high.log",
    }
    if not any(k in data for k in mode_files.values()):
        print(f"  no ttft logs for {model_tag} - skipping")
        return
    ttft_series, tpot_series = {}, {}
    for mode, key in mode_files.items():
        if key not in data:
            continue
        d = data[key]
        ttft_series[mode] = ([d.get(v, {}).get("ttft", np.nan) for v in VARIANTS],
                             [0]*len(VARIANTS))
        tpot_series[mode] = ([d.get(v, {}).get("tpot", np.nan) for v in VARIANTS],
                             [d.get(v, {}).get("tpot_sd", 0) for v in VARIANTS])
    fig, ax = plt.subplots(figsize=(7, 4))
    grouped_bar(ax, VARIANTS, ttft_series, "TTFT (ms)", f"Time to first token ({label})")
    fig.tight_layout(); fig.savefig(out_ttft, dpi=300); plt.close(fig)
    print(f"  wrote {out_ttft.name}")
    fig, ax = plt.subplots(figsize=(7, 4))
    grouped_bar(ax, VARIANTS, tpot_series, "TPOT (ms)", f"Time per output token ({label})")
    fig.tight_layout(); fig.savefig(out_tpot, dpi=300); plt.close(fig)
    print(f"  wrote {out_tpot.name}")


def fig_jpt_per_model(data, model_tag, label, out):
    """Energy per token chart for a single model, 3 bars per variant (Auto/LPM/HPM)."""
    mode_files = {
        "Auto": f"{model_tag}_pm-auto.log",
        "LPM":  f"{model_tag}_pm-low.log",
        "HPM":  f"{model_tag}_pm-high.log",
    }
    if not any(k in data for k in mode_files.values()):
        print(f"  no gpu logs for {model_tag} - skipping")
        return
    series = {}
    for mode, key in mode_files.items():
        if key not in data:
            continue
        d = data[key]
        series[mode] = ([d.get(v, {}).get("jpt", np.nan) for v in VARIANTS],
                        [d.get(v, {}).get("jpt_sd", 0) for v in VARIANTS])
    fig, ax = plt.subplots(figsize=(7, 4))
    grouped_bar(ax, VARIANTS, series, "J/tok", f"Energy per token across power modes ({label})")
    fig.tight_layout(); fig.savefig(out, dpi=300); plt.close(fig)
    print(f"  wrote {out.name}")


def fig_d_wall_by_powermode(data, out):
    """Wall time across 4 variants, grouped by power mode."""
    mode_files = {
        "Auto": "qwen-0.5b_pm-auto.log",
        "LPM": "qwen-0.5b_pm-low.log",
        "HPM": "qwen-0.5b_pm-high.log",
    }
    series = {}
    for mode, fname in mode_files.items():
        if fname not in data:
            continue
        d = data[fname]
        vals = [d.get(v, {}).get("wall", np.nan) for v in VARIANTS]
        errs = [d.get(v, {}).get("wall_sd", 0) for v in VARIANTS]
        series[mode] = (vals, errs)
    fig, ax = plt.subplots(figsize=(7, 4))
    grouped_bar(ax, VARIANTS, series, "Wall time (s)", "Wall time across power modes (Qwen-0.5B)")
    fig.tight_layout()
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print(f"  wrote {out.name}")


def main():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "legend.fontsize": 9,
    })

    # logs are data/<platform>/<experiment>/<model>__<knob>__n<trials>.log; the
    # figure functions key on the short name (qwen-0.5b_pm-auto.log), so map to
    # that here. highest n wins if a config was run at more than one count.
    def collect(subdir, prefix=""):
        found = {}
        d = DATA / subdir
        for path in sorted(d.glob("*.log")) if d.is_dir() else []:
            stem = path.stem                       # model__knob__nN
            parts = stem.split("__")
            if len(parts) != 3:
                print(f"  skipping unrecognised name: {path.name}")
                continue
            model, knob, ntag = parts
            n = int(ntag.lstrip("n")) if ntag.lstrip("n").isdigit() else 0
            key = f"{prefix}{model}_{knob}.log"
            if key in found and found[key][0] >= n:
                continue
            parsed = parse_log(path)
            if parsed:
                found[key] = (n, parsed)
                print(f"parsed {subdir}/{path.name}: {len(parsed)} variants, n={n}")
        return {k: v[1] for k, v in found.items()}

    data = {}
    data.update(collect("apple/gpu_sweep"))
    data.update(collect("apple/gpu_ttft_tpot", prefix="ttft__"))
    # NVIDIA lives under clk-<mhz>; keep it separately keyed so it cannot collide
    data.update({f"nv__{k}": v for k, v in collect("nvidia/gpu_sweep").items()})
    data.update({f"nvttft__{k}": v for k, v in collect("nvidia/gpu_ttft_tpot").items()})

    if not data:
        print("no log data found")
        return

    print()
    print("rendering figures...")
    fig_a_jpt_by_powermode(data, FIGS_GPU / "energy_per_token_across_power_modes.png")
    fig_b_jpt_by_model(data, FIGS_GPU / "energy_per_token_across_models.png")
    fig_c_breakdown_stacked(data, FIGS_GPU / "energy_breakdown_per_channel.png")
    fig_d_wall_by_powermode(data, FIGS_GPU / "wall_time_across_power_modes.png")
    fig_e_acc_vs_jpt(data, FIGS_ACC / "accuracy_vs_energy.png")
    fig_f_ttft_tpot(data, FIGS_TTFT / "time_to_first_token.png", FIGS_TTFT / "time_per_output_token.png")

    models = (
        ("qwen-0.5b", "Qwen-0.5B"),
        ("qwen-1.5b", "Qwen-1.5B"),
        ("llama-1b",  "Llama-3.2-1B"),
    )
    for tag, label in models:
        fig_ttft_tpot_per_model(
            data, tag, label,
            FIGS_TTFT / f"ttft_{tag}.png",
            FIGS_TTFT / f"tpot_{tag}.png",
        )
        fig_jpt_per_model(
            data, tag, label,
            FIGS_GPU / f"energy_per_token_{tag}.png",
        )
    print(f"\nfigures landed in: {FIGS_GPU.parent}")


if __name__ == "__main__":
    main()
