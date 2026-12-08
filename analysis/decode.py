"""Decode speed, memory traffic and the power/speed split of energy per token, one request at a time.
usage: uv run --with matplotlib python analysis/decode.py   (writes decode.csv, decode_fit.csv, bandwidth.png)

Decode speed leaves out the first token: (tokens - 1) / (wall - TTFT), summed over the requests of a pass
with at least 16 tokens. Bytes per token are the weights read per step (model_bytes.csv) plus the f16 KV cache
read at each position. Peak bandwidth: Orin Nano Super 102 GB/s, M4 Pro 273 GB/s, RTX 8000 672 GB/s (vendor specs).
"""
import csv
import re

import numpy as np

import common as cm

PEAK = {"orin-nano": 102.0, "apple-m4": 273.0, "rtx8000": 672.0}
MB = {r["model"]: r for r in csv.DictReader(open(cm.OUT / "model_bytes.csv"))}
GB = {k: int(MB[k]["read_bytes"]) / 1e9 for k, _ in cm.MODELS}
KEYS = ["dec_tps", "agg_tps", "weight_gbs", "kv_gbs", "total_gbs", "peak_pct", "kv_pct", "ms_per_tok",
        "power_raw", "power_net", "idle_w", "raw_jt", "net_jt", "idle_jt"]


def decode_stats(path, key):
    kvb = int(MB[key]["kv_bytes_per_pos"])
    steps = t = kv = 0.0
    for r in cm.TRIAL.findall(path.read_text()):
        wall, tok, ttft, n_in = float(r[0]), int(r[5]), float(r[6]) / 1000, int(r[4])
        if tok < 16 or wall <= ttft:
            continue
        steps += tok - 1
        t += wall - ttft
        kv += kvb * ((tok - 1) * n_in + (tok - 1) * tok / 2)
    w = GB[key] * 1e9 * steps
    return {"dec_tps": steps / t, "weight_gbs": w / t / 1e9, "kv_gbs": kv / t / 1e9,
            "kv_pct": 100 * kv / (kv + w), "ms_per_tok": 1000 * t / steps}


def stats(machine, key, knob):
    out = []
    for p in cm.runs(machine, key, knob):
        s = decode_stats(p["path"], key)
        s["total_gbs"] = s["weight_gbs"] + s["kv_gbs"]
        s["peak_pct"] = 100 * s["total_gbs"] / PEAK[machine]
        s["agg_tps"] = p["agg_tps"]
        s["idle_jt"] = p["raw_jt"] - p["net_jt"]
        for k in ("power_raw", "power_net", "idle_w", "raw_jt", "net_jt"):
            s[k] = p[k]
        out.append(s)
    return {k: cm.summ(out, k) for k in KEYS}


def levels(machine):
    out = list(cm.KNOBS[machine])
    if machine == "rtx8000":
        out += [(f"clk-{c}", f"{c} MHz") for c in cm.CLOCKS]
    return out


def pinned(knob):
    return knob.startswith("clk-") and knob[4:].isdigit()


def gpu_cap(machine, knob):
    """top GPU clock a level allows, from the log header (Orin) or the pin (RTX)"""
    if machine == "rtx8000":
        return float(knob.split("-")[1])
    log = cm.runs(machine, cm.MODELS[0][0], knob)[0]["path"]
    return float(re.search(r"range \d+-(\d+)", log.read_text())[1])


def fit(st, machine, kl):
    """time per token = a + read bytes / bw, and the same plus c per layer; least squares over the five models"""
    x = np.array([GB[k] for k, _ in cm.MODELS])
    n = np.array([int(MB[k]["layers"]) for k, _ in cm.MODELS])
    y = np.array([st[(machine, k, kl)]["ms_per_tok"]["mean"] for k, _ in cm.MODELS])
    b, a = np.polyfit(x, y, 1)
    r2 = 1 - ((y - (a + b * x)) ** 2).sum() / ((y - y.mean()) ** 2).sum()
    (a2, b2, c2), *_ = np.linalg.lstsq(np.column_stack([np.ones(5), x, n]), y, rcond=None)
    rms = [np.sqrt(((y - (a + b * x)) ** 2).mean()), np.sqrt(((y - (a2 + b2 * x + c2 * n)) ** 2).mean())]
    return a, 1000 / b, r2, a2, 1000 / b2, c2, rms[0], rms[1]


SLOTS = [0, 1, 2, 3.4, 4.4]


def figure(st):
    fig, axes = cm.plt.subplots(1, 3, figsize=(cm.FIG_W, 2.8))
    for ax, machine, letter in zip(axes, cm.MACHINES, "abc"):
        kl = dict(cm.KNOBS[machine])[cm.DEFAULT_KNOB[machine]]
        for x, (key, _) in zip(SLOTS, cm.MODELS):
            s = st[(machine, key, kl)]["peak_pct"]
            e = cm.nz(s["ci"])
            ax.bar([x], [s["mean"]], 0.8, yerr=[e], color=cm.COLOR[key], edgecolor=cm.INK, linewidth=0.35, capsize=1.5,
                   error_kw={"elinewidth": 0.6, "ecolor": cm.INK, "capthick": 0.6})
            ax.text(x, s["mean"] + e + 2, f"{s['mean']:.0f}", ha="center", va="bottom", fontsize=8.5, color=cm.INK)
        ax.axhline(100, color=cm.INK, ls="--", lw=0.9)
        ax.text(5.1, 102, f"peak {PEAK[machine]:.0f} GB/s", ha="right", va="bottom", fontsize=8.5, color=cm.INK)
        ax.set_ylim(0, 118)
        ax.set_yticks([0, 25, 50, 75, 100])
        ax.set_xlim(-0.7, 5.1)
        ax.grid(axis="x", visible=False)
        cm.style(ax, None, "Memory traffic (% of peak)" if letter == "a" else None)
        ax.set_yticks([0, 25, 50, 75, 100])
        cm.family_labels(ax, SLOTS)
        cm.panel_title(ax, letter, cm.MACHINES[machine])
    leg = cm.shared_legend(fig, cm.bar_handles(), 6)
    cm.finish(fig, axes, leg, "bandwidth.png", left=0.115, right=0.99, top=0.83, bottom=0.2, wspace=0.28)


st = {}
for machine in cm.MACHINES:
    for key, _ in cm.MODELS:
        for k, kl in levels(machine):
            st[(machine, key, kl)] = stats(machine, key, k)

with open(cm.OUT / "decode.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["machine", "model", "level", "gpu_clock_limit_mhz", "passes"] + [f"{k}{s}" for k in KEYS for s in ("", "_ci95")])
    for machine in cm.MACHINES:
        caps = {kl: (gpu_cap(machine, k) if machine == "orin-nano" or pinned(k) else "") for k, kl in levels(machine)}
        for key, _ in cm.MODELS:
            for _, kl in levels(machine):
                s = st[(machine, key, kl)]
                w.writerow([machine, cm.LABEL[key], kl, caps[kl], s["dec_tps"]["n"]] + [f"{s[k][x]:.5g}" for k in KEYS for x in ("mean", "ci")])

with open(cm.OUT / "decode_fit.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["machine", "level", "fixed_ms_per_token", "fit_bandwidth_gbs", "r2", "fixed2_ms", "bandwidth2_gbs",
                "ms_per_layer", "rms_ms", "rms2_ms"])
    for machine in cm.MACHINES:
        for _, kl in levels(machine):
            a, bw, r2, a2, bw2, c2, e1, e2 = fit(st, machine, kl)
            w.writerow([machine, kl, f"{a:.3f}", f"{bw:.1f}", f"{r2:.3f}", f"{a2:.3f}", f"{bw2:.1f}", f"{c2:.4f}", f"{e1:.3f}", f"{e2:.3f}"])

figure(st)
