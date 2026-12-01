"""Central configuration: every default parameter used by the experiments.

All experiment and plotting code reads its defaults from :data:`CONFIG` (full
runs) or :data:`QUICK_CONFIG` (smoke-test runs via ``run_all.py --quick``).
Changing a value here changes it everywhere.
"""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
RESULTS_DIR: Path = PROJECT_ROOT / "results"
FIGURES_DIR: Path = PROJECT_ROOT / "figures"

TOPOLOGIES: tuple[str, ...] = ("ER", "WS", "BA", "RGG")

CONFIG: dict[str, Any] = {
    # --- networks ---------------------------------------------------------
    "N": 2000,             # number of nodes
    "k": 6,                # target mean degree (must be even for WS / BA)
    "ws_p": 0.1,           # Watts-Strogatz rewiring probability
    "rgg_periodic": True,  # RGG on a unit torus (removes boundary effects)
    "seed": 20261118,      # master seed; all other seeds are derived from it
    # --- epidemic ---------------------------------------------------------
    # beta = 0.15, gamma = 0.1 gives transmissibility T = 0.64, above the
    # empirical RGG threshold (T_c ~ 0.5-0.6 for k = 6); beta = 0.05 (T = 0.35)
    # is sub-critical on the RGG.
    "beta": 0.15,          # per-contact, per-step transmission probability
    "gamma": 0.1,          # per-step recovery probability
    "n_seed": 1,           # initially infected nodes
    "t_max": 1000,         # maximum number of time steps
    "outbreak_threshold": 0.02,  # final attack fraction defining a major outbreak
    "outbreak_threshold_sensitivity": (0.02, 0.05, 0.10),  # robustness check
    # --- experiment sizes -------------------------------------------------
    "n_runs_curves": 300,
    "n_runs_sweep": 200,
    "n_beta_sweep": 30,
    "n_runs_phase": 100,
    "phase_k_values": (2, 4, 6, 8, 10, 12),
    "n_beta_phase": 20,
    "n_runs_clustering": 200,
    "clustering_p_values": 13,   # log-spaced points between 1e-3 and 1
    "n_runs_intervention": 200,
    "coverage_values": (0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30),
    # --- statistics -------------------------------------------------------
    "ci_level": 0.95,
    "n_bootstrap": 2000,
    # --- visualisation ----------------------------------------------------
    "n_vis": 300,          # nodes in drawings / snapshots / PyVis / GIF
    "n_jobs": -1,          # joblib workers (-1 = all cores)
}

QUICK_CONFIG: dict[str, Any] = deepcopy(CONFIG)
QUICK_CONFIG.update(
    {
        "N": 300,
        "n_runs_curves": 20,
        "n_runs_sweep": 10,
        "n_beta_sweep": 8,
        "n_runs_phase": 8,
        "phase_k_values": (2, 4, 6, 8),
        "n_beta_phase": 6,
        "n_runs_clustering": 10,
        "clustering_p_values": 5,
        "n_runs_intervention": 10,
        "coverage_values": (0.0, 0.1, 0.2, 0.3),
        "n_bootstrap": 200,
        "n_vis": 150,
    }
)


def get_config(quick: bool = False) -> dict[str, Any]:
    """Return a fresh copy of the full or quick configuration.

    Args:
        quick: If True return :data:`QUICK_CONFIG`, else :data:`CONFIG`.

    Returns:
        A deep copy that callers may modify without side effects.
    """
    return deepcopy(QUICK_CONFIG if quick else CONFIG)
