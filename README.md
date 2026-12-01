# SIR Epidemics on Network Topologies

Code, results and figures for a study of stochastic SIR epidemics on four
contact-network topologies with matched mean degree:

- **ER**: Erdős–Rényi random graph
- **WS**: Watts–Strogatz small world
- **BA**: Barabási–Albert preferential attachment (scale-free)
- **RGG**: random geometric graph on a unit torus

The experiments compare epidemic curves with a mean-field ODE, measure
epidemic thresholds against theory, map a phase diagram over mean degree and
transmissibility, sweep clustering via Watts–Strogatz rewiring, and compare
random, highest-degree and acquaintance vaccination.

## Installation

Requires Python 3.14 or newer (the version the results were produced with).

```
pip install -r requirements.txt
```

## Reproducing the results

```
python run_all.py            # full-size runs (as in the paper)
python run_all.py --quick    # small, fast smoke test (figures go to figures/quick/)
python run_all.py --force    # ignore cached results and recompute
python run_all.py --n-jobs 4 # limit the number of parallel workers
```

`run_all.py` first runs every experiment, saving raw results to `results/`,
then draws every figure into `figures/`. Result files are named after their
parameters and reused if present, so re-running is fast unless `--force` is
given. All randomness derives from one master seed, so runs are reproducible.

Run the tests with:

```
pytest
```

## Parameters

All defaults are in [`src/config.py`](src/config.py). The full run uses:

| Parameter | Value |
|---|---|
| Nodes N | 2000 |
| Target mean degree k | 6 |
| Transmission probability β (per contact, per step) | 0.15 |
| Recovery probability γ (per step) | 0.1 |
| Initially infected nodes | 1 |
| Maximum time steps | 1000 |
| Major-outbreak threshold (final attack fraction) | 0.02 (sensitivity check: 0.02, 0.05, 0.10) |
| WS rewiring probability (baseline networks) | 0.1 |
| Master seed | 20261118 |

| Experiment | Runs per setting | Grid |
|---|---|---|
| 1. Epidemic curves | 300 | one setting per topology |
| 2. Threshold sweep | 200 | 30 β values, uniform in transmissibility T ∈ [0.02, 0.98] |
| 3. Phase diagram | 100 | k ∈ {2, 4, 6, 8, 10, 12} × 20 β values, uniform in T ∈ [0.02, 0.98] |
| 4. Clustering sweep | 200 | 13 WS rewiring probabilities, log-spaced in [10⁻³, 1] |
| 5. Interventions | 200 | coverage 0–30 % in steps of 5 %, × 3 strategies |

## Outputs

| Figure | File |
|---|---|
| 1. The four topologies and their degree distributions | `figures/fig1_networks` |
| 2. S/I/R curves vs. mean-field ODE | `figures/fig2_sir_curves` |
| 3. Threshold sweep | `figures/fig3_threshold_sweep` |
| 4. Phase diagram | `figures/fig4_phase_diagram` |
| 5. Clustering sweep | `figures/fig5_clustering_sweep` |
| 6. Vaccination strategies | `figures/fig6_interventions` |
| 7. Spatial spread snapshots on an RGG | `figures/fig7_spread_snapshots` |

Each figure is saved as PNG (300 dpi) and PDF. Each experiment's raw results
(`.npz`) and summary table (`_summary.csv`) are in `results/`.

## Code layout

| File | Contents |
|---|---|
| `run_all.py` | Runs the full pipeline |
| `src/config.py` | All default parameters |
| `src/networks.py` | Network construction and structural comparison |
| `src/simulate.py` | Stochastic discrete-time SIR simulator |
| `src/ode.py` | Mean-field ODE and theoretical thresholds |
| `src/experiments.py` | Experiments 1–5 and the spread visualisation run |
| `src/plots.py` | Figures |
| `tests/` | Tests of the simulator and ODE |

## License

MIT; see [LICENSE](LICENSE).
