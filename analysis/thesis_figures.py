"""Rebuilds every thesis figure, CSV and table into figures/thesis/.
usage: uv run --with matplotlib python analysis/thesis_figures.py
"""
import runpy
from pathlib import Path

here = Path(__file__).resolve().parent
for name in ("fig_knobs.py", "fig_concurrency.py", "fig_open_loop.py", "tables.py"):
    runpy.run_path(str(here / name), run_name="__main__")
