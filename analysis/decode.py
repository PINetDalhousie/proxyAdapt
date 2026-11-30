"""Decode speed, memory traffic and the power/speed split of energy per token, one request at a time.
usage: uv run --with matplotlib python analysis/decode.py   (writes decode.csv, decode_fit.csv, bandwidth.png)

Decode speed leaves out the first token: (tokens - 1) / (wall - TTFT), summed over the requests of a pass
with at least 16 tokens. Bytes per token are the weights read per step (model_bytes.csv) plus the f16 KV cache
read at each position. Peak bandwidth: Orin Nano Super 102 GB/s, M4 Pro 273 GB/s, RTX 8000 672 GB/s (vendor specs).
"""
import csv
import re

import numpy as np
from matplotlib.lines import Line2D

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


def figure(st):
    fig, axes = cm.plt.subplots(1, 3, figsize=(14, 5.6))
    a, b, c = axes
    for machine in cm.MACHINES:
        kl = dict(cm.KNOBS[machine])[cm.DEFAULT_KNOB[machine]]
        col = cm.MACHINE_COLOR[machine]
        for fam in (False, True):
            keys = sorted((k for k, _ in cm.MODELS if cm.is_llama(k) == fam), key=GB.get)
            y = [st[(machine, k, kl)]["peak_pct"]["mean"] for k in keys]
            e = [cm.nz(st[(machine, k, kl)]["peak_pct"]["ci"]) for k in keys]
            a.errorbar([GB[k] for k in keys], y, yerr=e, color=col, ls="--" if fam else "-",
                       marker="s" if fam else "o", ms=5, lw=1.7, capsize=2)
    a.axhline(100, color=cm.INK, ls=":", lw=1)
    a.set_ylim(0, 110)
    a.set_xlim(0, 2.2)
    cm.style(a, "Weights read per token (GB)", "Memory traffic (% of peak bandwidth)")
    a.set_title("(a) Traffic against peak, default setting", loc="left", fontsize=10.5)

    nudge = {"Qwen2.5 3B": 10, "Llama 3.2 1B": -8}
    for key, _ in cm.MODELS:
        y = [st[("rtx8000", key, f"{cl} MHz")]["total_gbs"]["mean"] for cl in cm.CLOCKS]
        e = [cm.nz(st[("rtx8000", key, f"{cl} MHz")]["total_gbs"]["ci"]) for cl in cm.CLOCKS]
        llama = cm.is_llama(key)
        b.errorbar(cm.CLOCKS, y, yerr=e, capsize=2, color=cm.MACHINE_COLOR["rtx8000"], ls="--" if llama else "-",
                   marker="s" if llama else "o", ms=4, lw=1.5)
        b.text(2160, y[-1] + nudge.get(cm.LABEL[key], 0), cm.LABEL[key], va="center", fontsize=8.5, color=cm.INK)
    b.axhline(PEAK["rtx8000"], color=cm.INK, ls=":", lw=1)
    b.text(2100, PEAK["rtx8000"] * 0.97, "peak 672 GB/s", ha="right", va="top", fontsize=8.5, color=cm.INK)
    b.set_ylim(0, PEAK["rtx8000"] * 1.1)
    b.set_xlim(200, 2750)
    b.set_xticks([300, 600, 900, 1200, 1500, 1800, 2100])
    cm.style(b, "Pinned GPU clock (MHz)", "Memory traffic (GB / s)")
    b.set_title("(b) Quadro RTX 8000: traffic against clock", loc="left", fontsize=10.5)

    c.plot([0, 105], [0, 105], color="#BBBBBB", lw=1.2, zorder=1)
    for machine in ("orin-nano", "rtx8000"):
        lv = [(k, kl) for k, kl in levels(machine) if machine == "orin-nano" or pinned(k)]
        caps = [gpu_cap(machine, k) for k, _ in lv]
        x = [100 * v / max(caps) for v in caps]
        col = cm.MACHINE_COLOR[machine]
        ys = []
        for key, _ in cm.MODELS:
            top = st[(machine, key, lv[int(np.argmax(caps))][1])]["dec_tps"]["mean"]
            y = [100 * st[(machine, key, kl)]["dec_tps"]["mean"] / top for _, kl in lv]
            ys.append(y)
            c.plot(x, y, color=col, lw=0.9, alpha=0.35, ls="--" if cm.is_llama(key) else "-")
        c.plot(x, np.mean(ys, axis=0), color=col, lw=2.2, marker="o", ms=5)
    c.set_xlim(0, 105)
    c.set_ylim(0, 110)
    cm.style(c, "GPU clock limit (% of the highest setting)", "Decode speed (% of the highest setting)")
    c.set_title("(c) Decode speed against GPU clock", loc="left", fontsize=10.5)
    for ax in axes:
        ax.grid(axis="x", color="#F0F0F0", linewidth=0.5)

    handles = [Line2D([], [], color=cm.MACHINE_COLOR[m], lw=2, label=n) for m, n in cm.MACHINES.items()]
    handles += [Line2D([], [], color=cm.MUTED, marker="o", ls="-", label="Qwen2.5"),
                Line2D([], [], color=cm.MUTED, marker="s", ls="--", label="Llama 3.2"),
                Line2D([], [], color=cm.INK, ls=":", lw=1, label="peak bandwidth"),
                Line2D([], [], color="#BBBBBB", lw=1.2, label="speed in proportion to clock")]
    leg = fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.05, 0.9), ncol=7, fontsize=9, columnspacing=1.4)
    cm.title(fig, "Single-user decode does not reach memory bandwidth on any machine",
             "One request at a time, 541 IFEval prompts, mean of 5 passes; error bars are 95% CI across passes.")
    kv = max(v["kv_pct"]["mean"] for v in st.values())
    caps = ", ".join(f"{gpu_cap('orin-nano', k):.0f}" for k, _ in cm.KNOBS["orin-nano"])
    cm.caption(fig, "Traffic = decode speed (tokens after the first, over wall time minus TTFT) x bytes read per token (GGUF weights, plus the f16 KV cache, "
               f"at most {kv:.1f}% of the bytes).\nPeak: " + ", ".join(f"{v:.0f}" for v in PEAK.values()) + " GB/s (vendor specs). "
               f"(c) Orin points are the 15 W, 25 W and MAXN SUPER modes (GPU limit {caps} MHz); RTX points are the pinned clocks;\n"
               "bold lines are the mean of the 5 models, thin lines single models. n = 5 passes per point (4 for Llama 3.2 1B at 1050 MHz).")
    fig.subplots_adjust(left=0.06, right=0.99, top=0.78, bottom=0.22, wspace=0.27)
    cm.legend_clear(fig, leg, axes)
    cm.save(fig, "bandwidth.png")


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
