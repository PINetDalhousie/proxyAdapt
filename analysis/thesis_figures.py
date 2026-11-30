"""Rebuilds every thesis figure, CSV and table into figures/thesis/.
usage: uv run --with matplotlib python analysis/thesis_figures.py
model_bytes.csv comes from analysis/model_bytes.py (needs --with gguf and the model files), run it only if a model changes.
"""
import runpy
from pathlib import Path

here = Path(__file__).resolve().parent
for name in ("passes.py", "fig_knobs.py", "fig_concurrency.py", "fig_open_loop.py", "decode.py", "fig_power.py", "cap16.py", "fig_mac_auto.py", "fig_idle.py", "tables.py"):
    runpy.run_path(str(here / name), run_name="__main__")
