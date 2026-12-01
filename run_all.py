"""Run the full pipeline: build networks, run every experiment, make every figure.

Usage::

    python run_all.py            # full-size runs (CONFIG)
    python run_all.py --quick    # small smoke-test runs (QUICK_CONFIG)
    python run_all.py --force    # ignore cached results and recompute

The pipeline has two phases: first ALL experiments are run (each one saves its
results to ``results/``), then ALL figures are drawn from those results into
``figures/`` (``figures/quick/`` with ``--quick``). Experiments are cached by
parameter-encoded file names, so re-running is cheap unless ``--force`` is
given. A failing experiment or figure is reported and the rest still run.
"""

from __future__ import annotations

import argparse
import sys
import time
import traceback
from collections.abc import Callable
from pathlib import Path
from typing import Any

from src.config import FIGURES_DIR, PROJECT_ROOT, RESULTS_DIR, get_config
from src.experiments import (
    EXPERIMENT_IDS,
    build_networks,
    clustering_sweep,
    epidemic_curves,
    interventions,
    phase_diagram,
    result_path,
    spread_vis,
    threshold_sweep,
)
from src.networks import comparison_table
from src.plots import (
    make_pyvis_html,
    make_spread_gif,
    plot_clustering_sweep,
    plot_epidemic_curves,
    plot_interventions,
    plot_networks,
    plot_phase_diagram,
    plot_spread_snapshots,
    plot_threshold_sweep,
)


def _rel(p: Any) -> str:
    try:
        return str(Path(p).relative_to(PROJECT_ROOT))
    except (TypeError, ValueError):
        return str(p)


# --- experiments ------------------------------------------------------------------
# Each returns its data dict, which must contain "path" (the saved results file)
# and "cached" (True if loaded from disk).


def exp_network_table(cfg: dict[str, Any], force: bool) -> dict[str, Any]:
    """Structural comparison table of the four topologies (Table 1)."""
    path = result_path("network_table", {"N": cfg["N"], "k": cfg["k"], "wsp": cfg["ws_p"], "seed": cfg["seed"]}, "csv")
    if path.exists() and not force:
        import pandas as pd

        return {"summary": pd.read_csv(path, index_col="topology"), "path": path, "cached": True}
    return {"summary": comparison_table(build_networks(cfg), path), "path": path, "cached": False}


# (title, EXPERIMENT_IDS key, function, summary columns to print or None for all)
EXPERIMENTS: list[tuple[str, str, Callable[[dict[str, Any], bool], dict[str, Any]], list[str] | None]] = [
    ("Table 1: network comparison", "network_table", exp_network_table, None),
    ("Experiment 1: epidemic curves", "epidemic_curves", epidemic_curves,
     ["n_runs", "n_major", "p_outbreak", "final_size", "peak", "t_peak"]),
    ("Experiment 2: threshold sweep", "threshold_sweep", threshold_sweep,
     ["topology", "T", "p_outbreak", "final_size", "peak"]),
    ("Experiment 3: phase diagram", "phase_diagram", phase_diagram, ["topology", "k", "T", "p_outbreak"]),
    ("Experiment 4: clustering sweep", "clustering_sweep", clustering_sweep,
     ["p", "C_over_C0", "L_over_L0", "p_outbreak", "final_size", "peak", "t_peak"]),
    ("Experiment 5: interventions", "interventions", interventions,
     ["topology", "strategy", "coverage", "p_outbreak", "mean_attack_all"]),
    ("Visualisation run: spread on small RGG", "spread_vis", spread_vis, None),
]

# (title, experiment key whose data it draws or None, plot function, file stem)
PLOTS: list[tuple[str, str | None, Callable[..., list[Path]], str]] = [
    ("Figure 1: network panel", None, plot_networks, "fig1_networks"),
    ("Figure 2: S/I/R curves vs ODE", "epidemic_curves", plot_epidemic_curves, "fig2_sir_curves"),
    ("Figure 3: threshold sweep", "threshold_sweep", plot_threshold_sweep, "fig3_threshold_sweep"),
    ("Figure 4: phase diagram", "phase_diagram", plot_phase_diagram, "fig4_phase_diagram"),
    ("Figure 5: clustering sweep", "clustering_sweep", plot_clustering_sweep, "fig5_clustering_sweep"),
    ("Figure 6: interventions", "interventions", plot_interventions, "fig6_interventions"),
    ("Figure 7: spatial spread snapshots", "spread_vis", plot_spread_snapshots, "fig7_spread_snapshots"),
    ("Animated GIF of spread", "spread_vis", make_spread_gif, "spread_rgg"),
    ("Interactive PyVis page", "spread_vis", make_pyvis_html, "network_rgg_spread"),
]


def _print_summary(df: Any, cols: list[str] | None, max_rows: int = 16) -> None:
    import pandas as pd

    df = df if cols is None else df[[c for c in cols if c in df.columns or c == df.index.name]]
    with pd.option_context("display.max_rows", max_rows, "display.width", 140):
        text = df.round(4).to_string(max_rows=max_rows)
    print("\n".join("      " + line for line in text.splitlines()))


# --- driver -----------------------------------------------------------------------


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--quick", action="store_true", help="small, fast smoke-test configuration (QUICK_CONFIG)")
    ap.add_argument("--force", action="store_true", help="recompute even if cached results exist")
    ap.add_argument("--n-jobs", type=int, default=None, help="override joblib worker count (default from config)")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    cfg = get_config(quick=args.quick)
    if args.n_jobs is not None:
        cfg["n_jobs"] = args.n_jobs
    # quick-mode figures go to a subfolder so they never overwrite full-size ones
    # (results need no such split: their file names already encode N, runs, ...)
    cfg["figures_dir"] = FIGURES_DIR / "quick" if args.quick else FIGURES_DIR

    mode = "QUICK" if args.quick else "FULL"
    print(f"=== run_all.py [{mode}] ===")
    print(f"N={cfg['N']}  k={cfg['k']}  beta={cfg['beta']}  gamma={cfg['gamma']}  "
          f"seed={cfg['seed']}  n_jobs={cfg['n_jobs']}  force={args.force}")
    print(f"results -> {_rel(RESULTS_DIR)}/   figures -> {_rel(cfg['figures_dir'])}/\n", flush=True)

    missing = [k for k in EXPERIMENT_IDS if k not in {key for _, key, _, _ in EXPERIMENTS}]
    if missing:  # guard against adding an experiment id without wiring it up here
        print(f"WARNING: experiments with no entry in run_all.py: {', '.join(missing)}\n")

    t_all = time.perf_counter()
    results: dict[str, dict[str, Any]] = {}
    outputs: list[str] = []
    failed: list[str] = []

    # --- phase 1: all experiments ---
    n = len(EXPERIMENTS)
    print(f"--- Phase 1/2: experiments ({n}) ---", flush=True)
    for i, (title, key, fn, cols) in enumerate(EXPERIMENTS, 1):
        print(f"[exp {i}/{n}] START {title} ...", flush=True)
        t0 = time.perf_counter()
        try:
            data = fn(cfg, args.force)
        except Exception as exc:  # keep going so one failure doesn't hide the rest
            traceback.print_exc()
            failed.append(f"{title}: {type(exc).__name__}: {exc}")
            print(f"[exp {i}/{n}] FAILED {title} after {time.perf_counter() - t0:.1f}s\n", flush=True)
            continue
        results[key] = data
        status = "loaded from cache" if data.get("cached") else "computed"
        _print_summary(data["summary"], cols)
        print(f"[exp {i}/{n}] SAVED  {title} -> {_rel(data['path'])} "
              f"({status}, {time.perf_counter() - t0:.1f}s)\n", flush=True)
        outputs.append(_rel(data["path"]))

    # --- phase 2: all figures ---
    n = len(PLOTS)
    print(f"--- Phase 2/2: figures ({n}) ---", flush=True)
    for i, (title, key, fn, stem) in enumerate(PLOTS, 1):
        if key is not None and key not in results:
            print(f"[fig {i}/{n}] SKIP   {title} (experiment '{key}' failed)", flush=True)
            failed.append(f"{title}: skipped, experiment '{key}' failed")
            continue
        print(f"[fig {i}/{n}] START  {title} ...", flush=True)
        t0 = time.perf_counter()
        try:
            paths = fn(results.get(key) if key else None, cfg, name=stem, outdir=cfg["figures_dir"])
        except Exception as exc:
            traceback.print_exc()
            failed.append(f"{title}: {type(exc).__name__}: {exc}")
            print(f"[fig {i}/{n}] FAILED {title}", flush=True)
            continue
        print(f"[fig {i}/{n}] SAVED  {title} -> {', '.join(_rel(p) for p in paths)} "
              f"({time.perf_counter() - t0:.1f}s)", flush=True)
        outputs += [_rel(p) for p in paths]

    print(f"\n=== finished in {time.perf_counter() - t_all:.1f}s ===")
    print("Outputs:")
    for o in outputs:
        print(f"  - {o}")
    if failed:
        print("FAILED:")
        for f in failed:
            print(f"  - {f}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
