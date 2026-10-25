"""Shared bits for the figure scripts: repo import path, colours, run lookup."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gate_verify.experiments.report_tables import METHOD_ORDER, load_results  # noqa: E402,F401

# Okabe-Ito colour-blind-safe palette, one fixed colour per method
COLORS = {"full_ft": "#444444", "gate_verify": "#0072B2", "fixed_time_top_k_15": "#009E73",
          "fixed_time_middle_k_15": "#E69F00", "fixed_time_last_k_15": "#CC79A7", "fixed_time_bottom_k_15": "#D55E00",
          "fixed_time_random_k_15": "#999999", "fixed_time_first_k_15": "#56B4E9", "fixed_middle_k": "#F0E442"}


def color(method: str) -> str:
    return COLORS.get(method, "#000000")


def pick(results, dataset, method, seed):
    for r in results:
        if r["dataset"] == dataset and r["method"] == method and r["seed"] == seed:
            return r
    return None
