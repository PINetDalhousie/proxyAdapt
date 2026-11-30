"""LaTeX tables and derived numbers for the thesis, from the CSVs the fig_*.py scripts write.
usage: python3 analysis/tables.py   (writes figures/thesis/tables/*.tex and figures/thesis/numbers.txt)
"""
import csv
import math
import statistics
from collections import defaultdict
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "figures" / "thesis"
TAB = OUT / "tables"
TAB.mkdir(exist_ok=True)
ORDER = ["Qwen2.5 0.5B", "Qwen2.5 1.5B", "Qwen2.5 3B", "Llama 3.2 1B", "Llama 3.2 3B"]
MACH = {"orin-nano": "Jetson Orin Nano Super", "apple-m4": "Apple M4 Pro", "rtx8000": "Quadro RTX 8000"}
LEVELS = {
    "orin-nano": ["15 W", "25 W", "MAXN SUPER"],
    "apple-m4": ["Low Power", "Automatic", "High Power"],
    "rtx8000": ["100 W", "150 W", "200 W", "260 W"],
}
lines = []


def say(s=""):
    lines.append(s)


def rows(name):
    return list(csv.DictReader(open(OUT / name)))


def f(x):
    return float(x)


def j(x):
    x = f(x)
    return f"{x:.3f}" if x >= 0.1 else f"{x:.4f}"


def g3(x):
    return f"{x:.0f}" if x >= 100 else f"{x:.3g}"


def pct(a, b):
    return 100 * (f(a) / f(b) - 1)


def span(vals):
    lo, hi = min(vals), max(vals)
    return f"{lo:+.1f}% to {hi:+.1f}%" if abs(hi - lo) > 0.05 else f"{lo:+.1f}%"


def write_tab(name, cols, head, body):
    t = ["\\begin{tabular}{" + cols + "}", "\\toprule"] + head + ["\\midrule"] + body + ["\\bottomrule", "\\end{tabular}"]
    (TAB / name).write_text("\n".join(t) + "\n")


def knob_tables():
    for m, fname in [("orin-nano", "knob_orin.csv"), ("apple-m4", "knob_mac.csv"), ("rtx8000", "knob_rtx_cap.csv")]:
        d = {(r["model"], r["level"]): r for r in rows(fname)}
        lv = LEVELS[m]
        n = len(lv)
        head = [" & " + " & ".join(f"\\multicolumn{{3}}{{c}}{{{l}}}" for l in lv) + " \\\\",
                "".join(f"\\cmidrule(lr){{{2 + 3 * i}-{4 + 3 * i}}}" for i in range(n)),
                "Model" + " & J/tok & tok/s & W" * n + " \\\\"]
        body = []
        for mod in ORDER:
            cells = []
            for l in lv:
                r = d[(mod, l)]
                cells += [f"{j(r['net_jt'])} $\\pm$ {f(r['net_jt_ci95']):.{3 if f(r['net_jt']) >= 0.1 else 4}f}",
                          f"{f(r['tps']):.1f}", f"{f(r['power_raw']):.1f}"]
            body.append(mod + " & " + " & ".join(cells) + " \\\\")
        write_tab(fname.replace(".csv", ".tex"), "l" + "rrr" * n, head, body)

        say(f"== {MACH[m]} power knob, one request at a time (from {fname}); change against the top setting {lv[-1]}")
        for l in lv[:-1]:
            e = [pct(d[(x, l)]["net_jt"], d[(x, lv[-1])]["net_jt"]) for x in ORDER]
            s = [pct(d[(x, l)]["tps"], d[(x, lv[-1])]["tps"]) for x in ORDER]
            p = [pct(d[(x, l)]["power_raw"], d[(x, lv[-1])]["power_raw"]) for x in ORDER]
            say(f"  {l}: net J/tok {span(e)}, tok/s {span(s)}, power {span(p)}")
            for x, a, b, c in zip(ORDER, e, s, p):
                say(f"      {x:13} J/tok {a:+6.1f}%  tok/s {b:+6.1f}%  power {c:+6.1f}%")
        for l in lv:
            pw = [f(d[(x, l)]["power_raw"]) for x in ORDER]
            idle = [f(d[(x, l)]["idle_w"]) for x in ORDER]
            say(f"  {l}: average power {min(pw):.1f} to {max(pw):.1f} W, idle baseline {min(idle):.2f} to {max(idle):.2f} W")
        rel = [100 * f(d[(x, l)]["net_jt_ci95"]) / f(d[(x, l)]["net_jt"]) for x in ORDER for l in lv]
        say(f"  95% CI as % of the mean, net J/tok: median {statistics.median(rel):.2f}%, max {max(rel):.2f}%")
        say()


def clock_table():
    d = {(r["model"], int(r["clock_mhz"])): r for r in rows("rtx_clock_sweep.csv")}
    cap = {(r["model"], r["level"]): r for r in rows("knob_rtx_cap.csv")}
    say("== RTX 8000 pinned clock (rtx_clock_sweep.csv); default = unpinned at the 260 W limit (knob_rtx_cap.csv)")
    body = []
    for mod in ORDER:
        cl = sorted(c for x, c in d if x == mod)
        best = min(cl, key=lambda c: f(d[(mod, c)]["net_jt"]))
        braw = min(cl, key=lambda c: f(d[(mod, c)]["raw_jt"]))
        b, top, low = d[(mod, best)], d[(mod, 2100)], d[(mod, 300)]
        mid = d[(mod, 900)]
        body.append(f"{mod} & {best} & {j(b['net_jt'])} & {j(top['net_jt'])} & {j(low['net_jt'])} & "
                    f"{pct(b['net_jt'], top['net_jt']):+.1f}\\% & {pct(b['tps'], top['tps']):+.1f}\\% & {braw} & "
                    f"{g3(f(low['ttft_p50']))} & {g3(f(mid['ttft_p50']))} & {g3(f(b['ttft_p50']))} & {g3(f(top['ttft_p50']))} \\\\")
        say(f"  {mod:13} lowest net at {best} MHz {j(b['net_jt'])} J/tok ({pct(b['net_jt'], top['net_jt']):+.1f}% vs 2100, "
            f"{pct(b['net_jt'], low['net_jt']):+.1f}% vs 300); tok/s {f(b['tps']):.1f} vs {f(top['tps']):.1f} at 2100 "
            f"({pct(b['tps'], top['tps']):+.1f}%); lowest raw at {braw} MHz; 300 MHz is {f(low['net_jt']) / f(b['net_jt']):.2f}x the lowest")
        c100 = cap[(mod, "100 W")]
        say(f"      100 W cap: {f(c100['tps']):.1f} tok/s, raw {j(c100['raw_jt'])} J/tok, {f(c100['power_raw']):.1f} W; "
            f"300 MHz pinned: {f(low['tps']):.1f} tok/s, raw {j(low['raw_jt'])}, {f(low['power_raw']):.1f} W "
            f"(speed {pct(c100['tps'], low['tps']):+.1f}%, raw J/tok {pct(c100['raw_jt'], low['raw_jt']):+.1f}%)")
        c150 = cap[(mod, "150 W")]
        near = min(cl, key=lambda c: abs(f(d[(mod, c)]["tps"]) - f(c150["tps"])))
        say(f"      150 W cap: {f(c150['tps']):.1f} tok/s, nearest pinned clock by speed {near} MHz ({f(d[(mod, near)]['tps']):.1f} tok/s)")
    write_tab("rtx_clock.tex", "lrrrrrrrrrrr",
              [" & & & & & & & & \\multicolumn{4}{c}{Median TTFT (ms) at} \\\\", "\\cmidrule(lr){9-12}",
               "Model & Lowest (MHz) & J/tok there & J/tok 2100 & J/tok 300 & Energy vs 2100 & Speed vs 2100 & Lowest raw (MHz) "
               "& 300 MHz & 900 MHz & Lowest & 2100 MHz \\\\"], body)
    idle = defaultdict(list)
    for (mod, c), r in d.items():
        idle[c].append(f(r["idle_w"]))
    say("  idle baseline by pinned clock (mean over models): " + ", ".join(f"{c}: {sum(v) / len(v):.1f} W" for c, v in sorted(idle.items())))
    say()


def conc_table():
    d = {(r["machine"], r["model"], int(r["clients"])): r for r in rows("concurrency.csv")}
    say("== Concurrency (concurrency.csv), default knob per machine")
    body = []
    for m in ["rtx8000", "apple-m4", "orin-nano"]:
        top = max(c for mm, _, c in d if mm == m)
        for mod in ORDER:
            a, e, t = d[(m, mod, 1)], d[(m, mod, 8)], d[(m, mod, top)]
            best = min((c for mm, x, c in d if mm == m and x == mod), key=lambda c: f(d[(m, mod, c)]["net_jt"]))
            trio = lambda k: " / ".join(g3(f(r[k])) for r in (a, e, t))
            body.append(f"{MACH[m] if mod == ORDER[0] else ''} & {mod} & {j(a['net_jt'])} & {j(e['net_jt'])} & "
                        f"{f(a['net_jt']) / f(e['net_jt']):.1f}$\\times$ & {f(e['agg_tps']) / f(a['agg_tps']):.1f}$\\times$ & "
                        f"{f(e['lat_p50']) / f(a['lat_p50']):.2f}$\\times$ & {best} & {top} & {trio('lat_p90')} & {trio('ttft_mean')} \\\\")
            say(f"  {MACH[m]:23} {mod:13} 1->8: J/tok {j(a['net_jt'])} -> {j(e['net_jt'])} ({f(a['net_jt']) / f(e['net_jt']):.2f}x lower), "
                f"tok/s x{f(e['agg_tps']) / f(a['agg_tps']):.2f}, median latency x{f(e['lat_p50']) / f(a['lat_p50']):.2f}, "
                f"p90 x{f(e['lat_p90']) / f(a['lat_p90']):.2f}, TTFT {f(a['ttft_mean']):.0f} -> {f(e['ttft_mean']):.0f} ms; "
                f"lowest J/tok at {best} clients ({j(d[(m, mod, best)]['net_jt'])}); at {top}: {j(t['net_jt'])} J/tok, {f(t['agg_tps']):.0f} tok/s")
        if mod == ORDER[-1] and m != "orin-nano":
            body.append("\\midrule")
    write_tab("concurrency.tex", "llrrrrrrrrr",
              ["Machine & Model & J/tok, 1 & J/tok, 8 & Energy drop & Throughput gain & Median latency & Lowest J/tok at & Top users "
               "& p90 latency (s), 1 / 8 / top & Mean TTFT (ms), 1 / 8 / top \\\\"], body)
    say()
    say("== Cross machine at the default knob (ratio to the Orin)")
    for c in (1, 8):
        for m in ["rtx8000", "apple-m4"]:
            e = [f(d[(m, x, c)]["net_jt"]) / f(d[("orin-nano", x, c)]["net_jt"]) for x in ORDER]
            s = [f(d[(m, x, c)]["agg_tps"]) / f(d[("orin-nano", x, c)]["agg_tps"]) for x in ORDER]
            say(f"  {c} client(s) {MACH[m]:16} / Orin: J/tok {min(e):.2f}x to {max(e):.2f}x, tok/s {min(s):.2f}x to {max(s):.2f}x")
            for x, a, b in zip(ORDER, e, s):
                say(f"      {x:13} J/tok {a:.2f}x  tok/s {b:.2f}x")
    say()


def open_table():
    d = rows("open_loop.csv")
    say("== Open loop (open_loop.csv): highest rate with p90 TTFT <= 2 s in 5/5 passes, and the ceiling")
    body = []
    for mod in ["Llama 3.2 1B", "Qwen2.5 3B"]:
        for m in ["orin-nano", "apple-m4", "rtx8000"]:
            rs = sorted((r for r in d if r["machine"] == m and r["model"] == mod), key=lambda r: f(r["offered"]))
            ok = [r for r in rs if r["passes_under_2s"] == r["passes"]]
            s = ok[-1]
            ceil = max(rs, key=lambda r: f(r["reqs_mean"]))
            part = [r for r in rs if 0 < int(r["passes_under_2s"]) < int(r["passes"])]
            note = f" ({part[0]['offered']} req/s passes {part[0]['passes_under_2s']}/{part[0]['passes']})" if part else ""
            body.append(f"{mod if m == 'orin-nano' else ''} & {MACH[m]} & {f(s['offered']):.3f} & {f(s['reqs_mean']):.3f} & {f(s['ttft_p90_ms_mean']):.0f} & "
                        f"{f(s['lat_p50_s_mean']):.1f} & {j(s['net_jt_mean'])} & {f(ceil['reqs_mean']):.3f} $\\pm$ {f(ceil['reqs_ci95']):.3f} \\\\")
            say(f"  {mod:13} {MACH[m]:23} sustained {f(s['offered']):.3f} req/s (achieved {f(s['reqs_mean']):.3f}, p90 TTFT "
                f"{f(s['ttft_p90_ms_mean']):.0f} +- {f(s['ttft_p90_ms_ci95']):.0f} ms, p50 latency {f(s['lat_p50_s_mean']):.1f} s, "
                f"net J/tok {j(s['net_jt_mean'])}); ceiling {f(ceil['reqs_mean']):.3f} +- {f(ceil['reqs_ci95']):.3f} at offered {ceil['offered']}{note}")
        if mod == "Llama 3.2 1B":
            body.append("\\midrule")
    write_tab("open_loop.tex", "llrrrrrr",
              ["Model & Machine & Sustained (req/s) & Achieved (req/s) & p90 TTFT (ms) & Median latency (s) & J/tok & Ceiling (req/s) \\\\"], body)
    say()


def model_table():
    d = {(r["machine"], r["model"]): r for r in rows("model_size.csv")}
    say("== Model size and family at the default knob (model_size.csv)")
    body = []
    for m in ["Quadro RTX 8000", "Apple M4 Pro", "Jetson Orin Nano Super"]:
        q, l = d[(m, "Qwen2.5 3B")], d[(m, "Llama 3.2 3B")]
        q1, l1 = d[(m, "Qwen2.5 1.5B")], d[(m, "Llama 3.2 1B")]
        body.append(f"{m} & {j(q['net_jt'])} & {j(l['net_jt'])} & {f(l['net_jt']) / f(q['net_jt']):.2f} & "
                    f"{f(q['tps']):.1f} & {f(l['tps']):.1f} & {f(l['tps']) / f(q['tps']):.2f} \\\\")
        say(f"  {m:23} Llama 3B / Qwen 3B: J/tok {f(l['net_jt']) / f(q['net_jt']):.3f}, tok/s {f(l['tps']) / f(q['tps']):.3f}; "
            f"Llama 1B / Qwen 1.5B: J/tok {f(l1['net_jt']) / f(q1['net_jt']):.3f}, tok/s {f(l1['tps']) / f(q1['tps']):.3f}")
        say("      tok/s x file GB: " + ", ".join(f"{x} {f(d[(m, x)]['tps_x_gb']):.0f}" for x in ORDER))
    write_tab("models.tex", "lrrrrrr",
              ["Machine & \\multicolumn{3}{c}{Energy per token, net of idle (J/token)} & \\multicolumn{3}{c}{tok/s} \\\\",
               "\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}",
               " & Qwen 3B & Llama 3B & Ratio & Qwen 3B & Llama 3B & Ratio \\\\"], body)
    say()


def normalised():
    d = defaultdict(list)
    for r in rows("normalised.csv"):
        d[(r["machine"], r["level"])].append((f(r["power_pct_of_top"]), f(r["net_jt_pct_of_top"]), f(r["tps_pct_of_top"])))
    say("== Normalised to each machine's top setting (normalised.csv), mean over the 5 models")
    for (m, l), v in d.items():
        n = len(v)
        say(f"  {m:23} {l:11} power {sum(x[0] for x in v) / n:5.1f}%  net J/tok {sum(x[1] for x in v) / n:5.1f}%  "
            f"tok/s {sum(x[2] for x in v) / n:5.1f}%  (J/tok range {min(x[1] for x in v):.1f} to {max(x[1] for x in v):.1f}%)")
    say()

PEAK = {"orin-nano": 102, "apple-m4": 273, "rtx8000": 672}
TOP = {"orin-nano": "MAXN SUPER", "apple-m4": "High Power", "rtx8000": "260 W"}
DEF = {"orin-nano": "25 W", "apple-m4": "High Power", "rtx8000": "260 W"}


def decode_block():
    d = {(r["machine"], r["model"], r["level"]): r for r in rows("decode.csv")}
    fit = {(r["machine"], r["level"]): r for r in rows("decode_fit.csv")}
    gb = {r["model"]: int(r["read_bytes"]) / 1e9 for r in rows("model_bytes.csv")}
    say("== Decode and memory traffic, one request at a time (decode.csv, decode_fit.csv, model_bytes.csv)")
    say("  bytes read per token (GB): " + ", ".join(f"{x} {gb[k]:.3f}" for x, k in zip(ORDER, gb)))
    kv = [f(r["kv_pct"]) for r in d.values()]
    say(f"  KV cache share of bytes read: {min(kv):.1f} to {max(kv):.1f}%")
    for m in MACH:
        lv = DEF[m]
        say(f"  {MACH[m]} at {lv}, peak {PEAK[m]} GB/s:")
        for x in ORDER:
            r = d[(m, x, lv)]
            say(f"      {x:13} decode {f(r['dec_tps']):6.1f} tok/s ({f(r['ms_per_tok']):5.2f} ms/token), traffic {f(r['total_gbs']):5.1f} GB/s "
                f"= {f(r['peak_pct']):4.1f} +- {f(r['peak_pct_ci95']):.1f}% of peak; speed over request time {f(r['agg_tps']):6.1f} tok/s")
        ft = fit[(m, lv)]
        say(f"      fit over the 5 models: {f(ft['fixed_ms_per_token']):.2f} ms per token fixed + bytes at {f(ft['fit_bandwidth_gbs']):.0f} GB/s "
            f"({100 * f(ft['fit_bandwidth_gbs']) / PEAK[m]:.0f}% of peak), r2 {f(ft['r2']):.3f}, rms error {f(ft['rms_ms']):.3f} ms")
        say(f"      with a per-layer term (3 numbers from 5 models, weak): {f(ft['fixed2_ms']):.2f} ms + bytes at {f(ft['bandwidth2_gbs']):.0f} GB/s "
            f"({100 * f(ft['bandwidth2_gbs']) / PEAK[m]:.0f}% of peak) + {1000 * f(ft['ms_per_layer']):.0f} us per layer, rms error {f(ft['rms2_ms']):.3f} ms")
    for m in ["orin-nano", "apple-m4", "rtx8000"]:
        say(f"  fit by level, {MACH[m]}: " + "; ".join(f"{r['level']} {f(r['fixed_ms_per_token']):.2f} ms + {f(r['fit_bandwidth_gbs']):.0f} GB/s"
                                                     for r in rows("decode_fit.csv") if r["machine"] == m))
    for a, b in [("Llama 3.2 3B", "Qwen2.5 3B"), ("Llama 3.2 1B", "Qwen2.5 1.5B")]:
        ka, kb = dict(zip(ORDER, gb))[a], dict(zip(ORDER, gb))[b]
        say(f"  {a} / {b}: bytes per token {gb[ka] / gb[kb]:.3f}x; decode speed " + ", ".join(
            f"{MACH[m]} {f(d[(m, a, DEF[m])]['dec_tps']) / f(d[(m, b, DEF[m])]['dec_tps']):.3f}x" for m in MACH))
    say("  decode speed ratio between machines at the default setting, against the ratio of peak bandwidth:")
    for a, b in [("apple-m4", "orin-nano"), ("rtx8000", "orin-nano"), ("rtx8000", "apple-m4")]:
        rs = [f(d[(a, x, DEF[a])]["dec_tps"]) / f(d[(b, x, DEF[b])]["dec_tps"]) for x in ORDER]
        say(f"      {MACH[a]} / {MACH[b]}: speed {min(rs):.2f}x to {max(rs):.2f}x, peak bandwidth {PEAK[a] / PEAK[b]:.2f}x")
    say("  Orin: decode speed and GPU clock limit relative to MAXN SUPER")
    for lv in ["15 W", "25 W"]:
        cap = f(d[("orin-nano", ORDER[0], lv)]["gpu_clock_limit_mhz"]) / f(d[("orin-nano", ORDER[0], "MAXN SUPER")]["gpu_clock_limit_mhz"])
        sp = [f(d[("orin-nano", x, lv)]["dec_tps"]) / f(d[("orin-nano", x, "MAXN SUPER")]["dec_tps"]) for x in ORDER]
        say(f"      {lv}: GPU clock limit {100 * cap:.1f}%, decode speed {100 * min(sp):.1f} to {100 * max(sp):.1f}%")
    say("  RTX pinned clock: decode speed relative to 2100 MHz, and traffic as % of peak")
    for c in ["300 MHz", "600 MHz", "900 MHz", "1050 MHz", "1200 MHz", "1350 MHz", "1500 MHz", "1800 MHz"]:
        sp = [f(d[("rtx8000", x, c)]["dec_tps"]) / f(d[("rtx8000", x, "2100 MHz")]["dec_tps"]) for x in ORDER]
        pk = [f(d[("rtx8000", x, c)]["peak_pct"]) for x in ORDER]
        say(f"      {c:9} clock {100 * int(c.split()[0]) / 2100:5.1f}%, speed {100 * min(sp):5.1f} to {100 * max(sp):5.1f}%, traffic {min(pk):4.1f} to {max(pk):4.1f}% of peak")
    say()


def split_block():
    d = {(r["machine"], r["model"], r["level"]): r for r in rows("decode.csv")}
    say("== Energy per token = power / speed (decode.csv). Speed is tokens over request time; net J/tok = net W / speed")
    for m in MACH:
        say(f"  {MACH[m]}")
        for lv in LEVELS[m]:
            pr = [f(d[(m, x, lv)]["power_raw"]) for x in ORDER]
            pi = [f(d[(m, x, lv)]["idle_w"]) for x in ORDER]
            sh = [100 * f(d[(m, x, lv)]["idle_jt"]) / f(d[(m, x, lv)]["raw_jt"]) for x in ORDER]
            say(f"      {lv:10} raw {min(pr):5.1f} to {max(pr):5.1f} W, idle {min(pi):5.1f} to {max(pi):5.1f} W, "
                f"idle share of raw J/tok {min(sh):4.1f} to {max(sh):4.1f}%")
        for lv in LEVELS[m][:-1]:
            np_ = [pct(d[(m, x, lv)]["power_net"], d[(m, x, TOP[m])]["power_net"]) for x in ORDER]
            sp = [pct(d[(m, x, lv)]["agg_tps"], d[(m, x, TOP[m])]["agg_tps"]) for x in ORDER]
            say(f"      {lv} against {TOP[m]}: net power {span(np_)}, speed {span(sp)}")
    say("  RTX pinned clock, per model: net power and speed at 300 MHz and at the lowest-net clock; share of net J/tok "
        "at the lowest-net clock that the 300 MHz net power accounts for")
    clocks = [f"{c} MHz" for c in (300, 450, 600, 750, 900, 1050, 1200, 1350, 1500, 1800, 2100)]
    for x in ORDER:
        best = min(clocks, key=lambda c: f(d[("rtx8000", x, c)]["net_jt"]))
        lo, b, hi = d[("rtx8000", x, "300 MHz")], d[("rtx8000", x, best)], d[("rtx8000", x, "2100 MHz")]
        share = 100 * f(lo["power_net"]) / f(b["agg_tps"]) / f(b["net_jt"])
        say(f"      {x:13} 300 MHz: {f(lo['power_net']):5.1f} W net at {f(lo['agg_tps']):5.1f} tok/s; {best}: {f(b['power_net']):5.1f} W at "
            f"{f(b['agg_tps']):5.1f} tok/s; 2100 MHz: {f(hi['power_net']):5.1f} W at {f(hi['agg_tps']):5.1f} tok/s; floor share {share:.0f}%")
        say(f"      {'':13} raw power 1350/1500/1800/2100 MHz: " + ", ".join(f"{f(d[('rtx8000', x, c)]['power_raw']):.1f}" for c in clocks[-4:])
            + " W; speed " + ", ".join(f"{f(d[('rtx8000', x, c)]['agg_tps']):.1f}" for c in clocks[-4:]) + " tok/s; raw J/tok min at "
            + min(clocks, key=lambda c: f(d[("rtx8000", x, c)]["raw_jt"])))
        a, z = d[("rtx8000", x, "1500 MHz")], d[("rtx8000", x, "2100 MHz")]
        say(f"      {'':13} 1500 -> 2100 MHz: raw power {f(z['power_raw']) - f(a['power_raw']):+.1f} W, speed {pct(z['agg_tps'], a['agg_tps']):+.1f}%, "
            f"idle {f(a['idle_w']):.1f} -> {f(z['idle_w']):.1f} W, raw J/tok {pct(z['raw_jt'], a['raw_jt']):+.1f}%, net J/tok {pct(z['net_jt'], a['net_jt']):+.1f}%")
    tr = [f(d[("rtx8000", x, "300 MHz")]["total_gbs"]) for x in ORDER]
    pw = [f(d[("rtx8000", x, "300 MHz")]["power_raw"]) for x in ORDER]
    mt, mp = sum(tr) / 5, sum(pw) / 5
    b = sum((a - mt) * (c - mp) for a, c in zip(tr, pw)) / sum((a - mt) ** 2 for a in tr)
    r2 = 1 - sum((c - (mp + b * (a - mt))) ** 2 for a, c in zip(tr, pw)) / sum((c - mp) ** 2 for c in pw)
    say("  RTX at 300 MHz, raw power against memory traffic: " + ", ".join(f"{x} {a:.0f} GB/s {c:.1f} W" for x, a, c in zip(ORDER, tr, pw))
        + f"; slope {b:.2f} W per GB/s, r2 {r2:.3f}")
    say("  RTX power limit against the pinned clock with the nearest speed")
    for x in ORDER:
        for lv in ["100 W", "150 W"]:
            r = d[("rtx8000", x, lv)]
            near = min(clocks, key=lambda c: abs(f(d[("rtx8000", x, c)]["agg_tps"]) - f(r["agg_tps"])))
            q = d[("rtx8000", x, near)]
            say(f"      {x:13} {lv}: {f(r['agg_tps']):5.1f} tok/s, raw {f(r['power_raw']):5.1f} W; nearest pin {near}: {f(q['agg_tps']):5.1f} tok/s, "
                f"raw {f(q['power_raw']):5.1f} W")
    say()


def users_block():
    d = {(r["machine"], r["model"], int(r["clients"])): r for r in rows("concurrency.csv")}
    say("== More users (concurrency.csv): speed per user (pool tok/s / users) and average power, relative to 1 user")
    for m in ["orin-nano", "apple-m4", "rtx8000"]:
        cs = sorted({c for mm, _, c in d if mm == m})
        for x in ORDER:
            one = d[(m, x, 1)]
            say(f"  {MACH[m]:23} {x:13} per-user speed " + ", ".join(f"c{c} {f(d[(m, x, c)]['agg_tps']) / c / f(one['agg_tps']):.2f}" for c in cs)
                + "; power " + ", ".join(f"c{c} {f(d[(m, x, c)]['power_raw']):.0f}" for c in cs) + " W")
    say()


def open_block():
    d = rows("open_loop.csv")
    say("== Open loop against the closed-loop rate (open_loop.csv); closed-loop rate = top offered / 1.1; "
        "in flight = achieved req/s x median latency (median, not mean, so approximate)")
    slots = {"orin-nano": 8, "apple-m4": 8, "rtx8000": 32}
    for mod in ["Llama 3.2 1B", "Qwen2.5 3B"]:
        for m in ["orin-nano", "apple-m4", "rtx8000"]:
            rs = sorted((r for r in d if r["machine"] == m and r["model"] == mod), key=lambda r: f(r["offered"]))
            closed = f(rs[-1]["offered"]) / 1.1
            ok = [i for i, r in enumerate(rs) if r["passes_under_2s"] == r["passes"]]
            i = ok[-1]
            nxt = rs[i + 1]
            ceil = max(rs, key=lambda r: f(r["reqs_mean"]))
            infl = [f(r["reqs_mean"]) * f(r["lat_p50_s_mean"]) for r in rs]
            say(f"  {mod:13} {MACH[m]:23} closed {closed:.3f} req/s; sustained {f(rs[i]['offered']):.3f} ({100 * f(rs[i]['offered']) / closed:.0f}%), "
                f"next {f(nxt['offered']):.3f} ({100 * f(nxt['offered']) / closed:.0f}%, {nxt['passes_under_2s']}/5, p90 TTFT {f(nxt['ttft_p90_ms_mean']):.0f} ms); "
                f"ceiling {100 * f(ceil['reqs_mean']) / closed:.0f}% of closed")
            say(f"      in flight by offered rate (of {slots[m]} slots): " + ", ".join(f"{r['offered']}: {v:.1f}" for r, v in zip(rs, infl)))
    say()


def machines_block():
    dd = {(r["machine"], r["model"], r["level"]): r for r in rows("decode.csv")}
    cc = {(r["machine"], r["model"], int(r["clients"])): r for r in rows("concurrency.csv")}
    gb = dict(zip(ORDER, (int(r["read_bytes"]) / 1e9 for r in rows("model_bytes.csv"))))
    say("== Machines compared at the default setting: net energy per GB of weights read (net J/tok / GB per token)")
    for c in (1, 8):
        for m in ["orin-nano", "apple-m4", "rtx8000"]:
            v = [f(cc[(m, x, c)]["net_jt"]) / gb[x] for x in ORDER]
            say(f"  {c} user(s) {MACH[m]:23} " + ", ".join(f"{x} {a:.3f}" for x, a in zip(ORDER, v)) + " J/GB")
    for m in ["orin-nano", "apple-m4", "rtx8000"]:
        pn = [f(dd[(m, x, DEF[m])]["power_net"]) for x in ORDER]
        say(f"  1 user {MACH[m]:23} net power {min(pn):.1f} to {max(pn):.1f} W")
    say("  1 user, each machine at its own lowest-energy power setting (knob levels only, no pinned clocks):")
    for x in ORDER:
        best = {m: min(LEVELS[m], key=lambda lv: f(dd[(m, x, lv)]["net_jt"])) for m in MACH}
        say(f"      {x:13} " + ", ".join(f"{MACH[m]} {best[m]} {j(dd[(m, x, best[m])]['net_jt'])}" for m in ["orin-nano", "apple-m4", "rtx8000"]))
    say("  1 user, Mac Automatic against Orin 25 W, net J/tok ratio: " + ", ".join(
        f"{x} {f(dd[('apple-m4', x, 'Automatic')]['net_jt']) / f(dd[('orin-nano', x, '25 W')]['net_jt']):.2f}x" for x in ORDER))
    say()


def size_block():
    dd = {(r["machine"], r["model"], r["level"]): r for r in rows("decode.csv")}
    gb = dict(zip(ORDER, (int(r["read_bytes"]) / 1e9 for r in rows("model_bytes.csv"))))
    say("== Model size: log-log slope of net J/tok and of decode time per token against bytes read per token, default setting")
    for m in ["orin-nano", "apple-m4", "rtx8000"]:
        x = [math.log(gb[k]) for k in ORDER]
        for key in ("net_jt", "ms_per_tok"):
            y = [math.log(f(dd[(m, k, DEF[m])][key])) for k in ORDER]
            mx, my = sum(x) / 5, sum(y) / 5
            b = sum((a - mx) * (c - my) for a, c in zip(x, y)) / sum((a - mx) ** 2 for a in x)
            r2 = 1 - sum((c - (my + b * (a - mx))) ** 2 for a, c in zip(x, y)) / sum((c - my) ** 2 for c in y)
            say(f"  {MACH[m]:23} {key:10} slope {b:.2f} (1 = proportional), r2 {r2:.3f}")
    say()


def cap16_block():
    d = {(r["model"], r["level"]): r for r in rows("cap16.csv")}
    say("== RTX power limit with 16 users (cap16.csv); change against 260 W at 16 users")
    for lv in ["100 W", "150 W", "200 W"]:
        e = [pct(d[(x, lv)]["net_jt"], d[(x, "260 W")]["net_jt"]) for x in ORDER]
        t = [pct(d[(x, lv)]["agg_tps"], d[(x, "260 W")]["agg_tps"]) for x in ORDER]
        say(f"  {lv}: net J/tok {span(e)}, throughput {span(t)}")
        for x, a, b in zip(ORDER, e, t):
            r = d[(x, lv)]
            say(f"      {x:13} J/tok {a:+6.1f}%  throughput {b:+6.1f}%  ({j(r['net_jt'])} J/tok, {f(r['agg_tps']):.0f} tok/s, "
                f"{f(r['power_raw']):.1f} W, n={r['passes']})")
    say()
    one = {(r["model"], r["level"]): r for r in rows("decode.csv") if r["machine"] == "rtx8000"}
    say("== RTX power limit with 16 users: net power (raw - idle) against 260 W, and 16-user over 1-user throughput at the same limit")
    for lv in ["100 W", "150 W", "260 W"]:
        for x in ORDER:
            r, z = d[(x, lv)], d[(x, "260 W")]
            pn = f(r["power_raw"]) - f(r["idle_w"])
            pz = f(z["power_raw"]) - f(z["idle_w"])
            say(f"  {lv:6} {x:13} net power {pn:5.1f} W ({100 * (pn / pz - 1):+.1f}%), throughput kept {100 * f(r['agg_tps']) / f(z['agg_tps']):.0f}%, "
                f"16 users / 1 user {f(r['agg_tps']) / f(one[(x, lv)]['agg_tps']):.2f}x")
    say()


def knob_latency_table():
    cols = [("ttft_p50", "Median time to first token (ms)"), ("lat_p50", "Median request latency (s)"), ("lat_p90", "p90 request latency (s)")]
    body = []
    for q, (key, title) in enumerate(cols):
        if q:
            body.append("\\midrule")
        body.append(f"\\multicolumn{{7}}{{l}}{{\\textit{{{title}}}}} \\\\")
        for m, fname in [("orin-nano", "knob_orin.csv"), ("apple-m4", "knob_mac.csv"), ("rtx8000", "knob_rtx_cap.csv")]:
            d = {(r["model"], r["level"]): r for r in rows(fname)}
            for i, l in enumerate(LEVELS[m]):
                body.append(f"{MACH[m] if i == 0 else ''} & {l} & " + " & ".join(g3(f(d[(x, l)][key])) for x in ORDER) + " \\\\")
    write_tab("knob_latency.tex", "llrrrrr", ["Machine & Setting & " + " & ".join(ORDER) + " \\\\"], body)


def cap_pin_table():
    d = {(r["machine"], r["model"], r["level"]): r for r in rows("decode.csv")}
    clocks = [f"{c} MHz" for c in (300, 450, 600, 750, 900, 1050, 1200, 1350, 1500, 1800, 2100)]
    body = []
    for x in ORDER:
        r = d[("rtx8000", x, "100 W")]
        near = min(clocks, key=lambda c: abs(f(d[("rtx8000", x, c)]["agg_tps"]) - f(r["agg_tps"])))
        q = d[("rtx8000", x, near)]
        body.append(f"{x} & {f(r['agg_tps']):.1f} & {f(r['power_raw']):.1f} & {near.split()[0]} & {f(q['agg_tps']):.1f} & {f(q['power_raw']):.1f} \\\\")
    write_tab("rtx_cap_pin.tex", "lrrrrr",
              [" & \\multicolumn{2}{c}{100 W limit} & \\multicolumn{3}{c}{Pinned clock with the nearest speed} \\\\",
               "\\cmidrule(lr){2-3}\\cmidrule(lr){4-6}",
               "Model & Speed (tok/s) & Power (W) & Clock (MHz) & Speed (tok/s) & Power (W) \\\\"], body)


def mac_block():
    d = rows("mac_auto_time.csv")
    say("== Mac power over time into a pass (mac_auto_time.csv): mean of the 5 models in windows of 0-1, 1-2.5, 2.5-5, 5-10 min")
    for mode in ("High Power", "Automatic"):
        r = [x for x in d if x["mode"] == mode]
        say(f"  {mode:10} power " + ", ".join(f"{f(x['power_w']):.1f} +- {f(x['power_w_ci95']):.1f}" for x in r)
            + " W; speed " + ", ".join(f"{f(x['tps']):.1f} +- {f(x['tps_ci95']):.1f}" for x in r) + " tok/s")
    say()


def idle_block():
    d = rows("idle_power.csv")
    say("== Idle baseline over the calibrations (idle_power.csv): mean, lowest and highest")
    for r in d:
        say(f"  {r['group']:16} {r['level']:30} {f(r['mean_w']):6.2f} W  (min {f(r['min_w']):.2f}, max {f(r['max_w']):.2f}, n {r['calibrations']})")
    say()


knob_tables()
clock_table()
conc_table()
open_table()
model_table()
normalised()
decode_block()
split_block()
users_block()
open_block()
machines_block()
size_block()
cap16_block()
mac_block()
idle_block()
knob_latency_table()
cap_pin_table()
(OUT / "numbers.txt").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
