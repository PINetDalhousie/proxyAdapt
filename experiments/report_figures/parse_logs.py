"""Parse the raw experiment logs (mean +/- sd) into figures/report/data.json."""
import re, json, os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
NV = f"{ROOT}/data/nvidia"
AP = f"{ROOT}/data/apple"
OUT = ROOT / "figures" / "report"
MODELS = ["qwen-0.5b", "qwen-1.5b", "llama-1b"]

def blocks(text):
    parts = re.split(r'=+\s*variant:\s*(\S+)\s*=+', text)
    return {parts[i]: parts[i + 1] for i in range(1, len(parts), 2)}

def stat(block, key):
    """Return (mean, sd) for a 'key: mean +/- sd' line; sd None if absent."""
    m = re.search(key + r'\s+([\d.]+)(?:\s*\+/-\s*([\d.]+))?', block)
    if not m:
        return (None, None)
    return (float(m.group(1)), float(m.group(2)) if m.group(2) else None)

import glob

def find_log(directory, model, knob):
    """Resolve <model>__<knob>__n<N>.log, preferring the highest trial count."""
    hits = glob.glob(f"{directory}/{model}__{knob}__n*.log")
    if not hits:
        return None
    def n_of(p):
        try:
            return int(p.rsplit("__n", 1)[1].split(".")[0])
        except (IndexError, ValueError):
            return 0
    return max(hits, key=n_of)


IDLE = re.compile(r'IdleBaseline\(mean=([\d.]+) W')

def idle_of(path):
    if not path or not os.path.exists(path):
        return None
    m = IDLE.search(open(path).read())
    return float(m.group(1)) if m else None


def parse_sweep(path):
    if not path or not os.path.exists(path):
        return {}
    out = {}
    for v, b in blocks(open(path).read()).items():
        jt, jsd = stat(b, r'J/tok \(net\):'); ts, tsd = stat(b, r'tok/s:')
        out[v] = {"jtok": jt, "jtok_sd": jsd, "tps": ts, "tps_sd": tsd, "wall": stat(b, r'wall:')[0]}
    return out

def parse_ttft(path):
    if not path or not os.path.exists(path):
        return {}
    out = {}
    for v, b in blocks(open(path).read()).items():
        tf, tfsd = stat(b, r'TTFT:'); tp, tpsd = stat(b, r'TPOT:')
        out[v] = {"ttft": tf, "ttft_sd": tfsd, "tpot": tp, "tpot_sd": tpsd}
    return out

data = {"nvidia": {}, "apple": {}, "idle": {"apple": [], "nvidia": {}, "nvidia_default": []}}
nvclocks = [300, 450, 600, 750, 900, 1050, 1200, 1350, 1500, 1800, 2100]   # NVIDIA locked SM clocks (MHz)
for m in MODELS:
    data["nvidia"][m] = {}
    for mhz in nvclocks:
        sw = parse_sweep(find_log(f"{NV}/gpu_sweep", m, f"clk-{mhz}"))
        tt = parse_ttft(find_log(f"{NV}/gpu_ttft_tpot", m, f"clk-{mhz}"))
        data["nvidia"][m][mhz] = {v: {**sw.get(v, {}), **tt.get(v, {})} for v in set(sw) | set(tt)}
        data["idle"]["nvidia"].setdefault(str(mhz), []).extend(
            w for w in (idle_of(find_log(f"{NV}/gpu_sweep", m, f"clk-{mhz}")),
                        idle_of(find_log(f"{NV}/gpu_ttft_tpot", m, f"clk-{mhz}"))) if w is not None)
    data["idle"]["nvidia_default"].extend(
        w for w in (idle_of(find_log(f"{NV}/gpu_sweep", m, "clk-default")),
                    idle_of(find_log(f"{NV}/gpu_ttft_tpot", m, "clk-default"))) if w is not None)
for m in MODELS:
    data["apple"][m] = {}
    for tag in ["auto", "low", "high"]:                # Apple power modes
        sw = parse_sweep(find_log(f"{AP}/gpu_sweep", m, f"pm-{tag}"))
        tt = parse_ttft(find_log(f"{AP}/gpu_ttft_tpot", m, f"pm-{tag}"))
        data["apple"][m][tag] = {v: {**sw.get(v, {}), **tt.get(v, {})} for v in set(sw) | set(tt)}
        data["idle"]["apple"].extend(
            w for w in (idle_of(find_log(f"{AP}/gpu_sweep", m, f"pm-{tag}")),
                        idle_of(find_log(f"{AP}/gpu_ttft_tpot", m, f"pm-{tag}"))) if w is not None)

data["nvidia_batch"] = {}                              # batch-size sweep at 900 MHz (variants b1..b128)
for m in MODELS:
    data["nvidia_batch"][m] = parse_sweep(find_log(f"{NV}/batch_size", m, "batchsweep"))

OUT.mkdir(parents=True, exist_ok=True)
json.dump(data, open(OUT / "data.json", "w"), indent=1)
bc = data["nvidia"]["qwen-0.5b"][600]["batch_cache"]
print("wrote figures/report/data.json  | sample nvidia qwen-0.5b@600 batch_cache:", {k: bc.get(k) for k in ("jtok", "jtok_sd")})
