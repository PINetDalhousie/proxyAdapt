"""Bytes each model reads per generated token, from the GGUF tensor table.
usage: uv run --with gguf python analysis/model_bytes.py   (writes figures/thesis/model_bytes.csv)

If the file has its own output.weight, token_embd is only looked up one row per token, so it is left out.
If not (Llama 3.2), token_embd is also the output matrix and is read in full.
KV bytes are per cached position, f16 K and V (llama-server default), all layers.
"""
import csv
from pathlib import Path

from gguf import GGUFReader

OUT = Path(__file__).resolve().parent.parent / "figures" / "thesis"
MODELS = ["qwen2.5-0.5b-instruct-q4_k_m", "qwen2.5-1.5b-instruct-q4_k_m", "qwen2.5-3b-instruct-q4_k_m",
          "Llama-3.2-1B-Instruct-Q4_K_M", "Llama-3.2-3B-Instruct-Q4_K_M"]


def field(r, key):
    f = r.fields[key]
    return int(f.parts[f.data[0]][0])


rows = []
for key in MODELS:
    path = Path.home() / "Honors" / "models" / f"{key}.gguf"
    r = GGUFReader(str(path))
    sizes = {t.name: int(t.n_bytes) for t in r.tensors}
    total = sum(sizes.values())
    read = total - sizes["token_embd.weight"] if "output.weight" in sizes else total
    arch = bytes(r.fields["general.architecture"].parts[-1]).decode()
    layers = field(r, f"{arch}.block_count")
    heads = field(r, f"{arch}.attention.head_count")
    kv_heads = field(r, f"{arch}.attention.head_count_kv")
    dim = field(r, f"{arch}.embedding_length")
    kv = layers * kv_heads * (dim // heads) * 2 * 2
    rows.append([key, path.stat().st_size, total, read, layers, kv_heads, dim // heads, kv])
    print(f"{key:32} file {path.stat().st_size / 1e9:.3f} GB, tensors {total / 1e9:.3f} GB, read per token "
          f"{read / 1e9:.3f} GB, {layers} layers, KV {kv} B per position")

with open(OUT / "model_bytes.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["model", "file_bytes", "tensor_bytes", "read_bytes", "layers", "kv_heads", "head_dim", "kv_bytes_per_pos"])
    w.writerows(rows)
