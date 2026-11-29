"""LaTeX tables and derived numbers for the thesis, from the CSVs the fig_*.py scripts write.
usage: python3 analysis/tables.py   (writes figures/thesis/tables/*.tex and figures/thesis/numbers.txt)
"""
import csv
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
        say(f"  95% CI as % of the mean, net J/tok: median {sorted(rel)[len(rel) // 2]:.2f}%, max {max(rel):.2f}%")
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
        body.append(f"{mod} & {best} & {j(b['net_jt'])} & {j(top['net_jt'])} & {j(low['net_jt'])} & "
                    f"{pct(b['net_jt'], top['net_jt']):+.1f}\\% & {pct(b['tps'], top['tps']):+.1f}\\% & {braw} \\\\")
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
    write_tab("rtx_clock.tex", "lrrrrrrr",
              ["Model & Lowest (MHz) & J/tok there & J/tok 2100 & J/tok 300 & Energy vs 2100 & Speed vs 2100 & Lowest raw (MHz) \\\\"], body)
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
            body.append(f"{MACH[m] if mod == ORDER[0] else ''} & {mod} & {j(a['net_jt'])} & {j(e['net_jt'])} & "
                        f"{f(a['net_jt']) / f(e['net_jt']):.1f}$\\times$ & {f(e['tps']) / f(a['tps']):.1f}$\\times$ & "
                        f"{f(e['lat_p50']) / f(a['lat_p50']):.2f}$\\times$ & {best} \\\\")
            say(f"  {MACH[m]:23} {mod:13} 1->8: J/tok {j(a['net_jt'])} -> {j(e['net_jt'])} ({f(a['net_jt']) / f(e['net_jt']):.2f}x lower), "
                f"tok/s x{f(e['tps']) / f(a['tps']):.2f}, median latency x{f(e['lat_p50']) / f(a['lat_p50']):.2f}, "
                f"p90 x{f(e['lat_p90']) / f(a['lat_p90']):.2f}, TTFT {f(a['ttft_mean']):.0f} -> {f(e['ttft_mean']):.0f} ms; "
                f"lowest J/tok at {best} clients ({j(d[(m, mod, best)]['net_jt'])}); at {top}: {j(t['net_jt'])} J/tok, {f(t['tps']):.0f} tok/s")
        if mod == ORDER[-1] and m != "orin-nano":
            body.append("\\midrule")
    write_tab("concurrency.tex", "llrrrrrr",
              ["Machine & Model & J/tok, 1 & J/tok, 8 & Energy drop & Throughput gain & Median latency & Lowest J/tok at \\\\"], body)
    say()
    say("== Cross machine at the default knob (ratio to the Orin)")
    for c in (1, 8):
        for m in ["rtx8000", "apple-m4"]:
            e = [f(d[(m, x, c)]["net_jt"]) / f(d[("orin-nano", x, c)]["net_jt"]) for x in ORDER]
            s = [f(d[(m, x, c)]["tps"]) / f(d[("orin-nano", x, c)]["tps"]) for x in ORDER]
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
            body.append(f"{mod if m == 'orin-nano' else ''} & {MACH[m]} & {f(s['offered']):.3f} & {f(s['ttft_p90_ms_mean']):.0f} & "
                        f"{f(s['lat_p50_s_mean']):.1f} & {j(s['net_jt_mean'])} & {f(ceil['reqs_mean']):.3f} $\\pm$ {f(ceil['reqs_ci95']):.3f} \\\\")
            say(f"  {mod:13} {MACH[m]:23} sustained {f(s['offered']):.3f} req/s (achieved {f(s['reqs_mean']):.3f}, p90 TTFT "
                f"{f(s['ttft_p90_ms_mean']):.0f} +- {f(s['ttft_p90_ms_ci95']):.0f} ms, p50 latency {f(s['lat_p50_s_mean']):.1f} s, "
                f"net J/tok {j(s['net_jt_mean'])}); ceiling {f(ceil['reqs_mean']):.3f} +- {f(ceil['reqs_ci95']):.3f} at offered {ceil['offered']}{note}")
        if mod == "Llama 3.2 1B":
            body.append("\\midrule")
    write_tab("open_loop.tex", "llrrrrr",
              ["Model & Machine & Sustained (req/s) & p90 TTFT (ms) & Median latency (s) & J/tok & Ceiling (req/s) \\\\"], body)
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
              ["Machine & \\multicolumn{3}{c}{Net J/tok} & \\multicolumn{3}{c}{tok/s} \\\\",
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


knob_tables()
clock_table()
conc_table()
open_table()
model_table()
normalised()
(OUT / "numbers.txt").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
