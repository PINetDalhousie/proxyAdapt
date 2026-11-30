"""RTX power limit with 16 users at once. usage: uv run --with matplotlib python analysis/cap16.py   (writes cap16.csv)"""
import csv

import common as cm

LEVELS = [("pl-100", "100 W"), ("pl-150", "150 W"), ("pl-200", "200 W"), ("clk-default", "260 W")]
KEYS = ["net_jt", "raw_jt", "agg_tps", "power_raw", "idle_w", "lat_p50", "ttft_mean"]

with open(cm.OUT / "cap16.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["model", "level", "passes"] + [f"{k}{s}" for k in KEYS for s in ("", "_ci95")])
    for key, label in cm.MODELS:
        for k, kl in LEVELS:
            ps = cm.runs("rtx8000", key, k, 16)
            s = {m: cm.summ(ps, m) for m in KEYS}
            w.writerow([label, kl, s["net_jt"]["n"]] + [f"{s[m][x]:.5g}" for m in KEYS for x in ("mean", "ci")])
