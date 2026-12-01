"""Experiments: each one runs simulations, saves raw results to ``results/`` and
returns them. Results are cached: if the output file already exists (its name
encodes every parameter) it is loaded instead of recomputed, unless
``force=True``.

Seeding
-------
Every random quantity derives from the master ``cfg["seed"]`` through
:func:`derive_seed`, which hashes (master seed, experiment id, topology id,
grid indices...) with :class:`numpy.random.SeedSequence`. Different
experiments and grid cells therefore use independent random streams, and any
single cell can be re-run in isolation.

Metrics (see :func:`summarize`)
-------------------------------
* outbreak: a run is a *major outbreak* if the fraction of nodes infected
  during the run, ``R(end) - R(0)`` (immunised nodes excluded), exceeds
  ``cfg["outbreak_threshold"]`` (default 0.02).
* outbreak probability with a Wilson score interval;
* final size, peak prevalence and time to peak, averaged over major outbreaks
  only, with percentile bootstrap intervals.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import networkx as nx
import numpy as np
from scipy.stats import norm

from src.config import RESULTS_DIR, TOPOLOGIES
from src.networks import comparison_table, make_networks
from src.simulate import pad_runs, run_many

EXPERIMENT_IDS = {
    "network_table": 0,
    "epidemic_curves": 1,
    "threshold_sweep": 2,
    "phase_diagram": 3,
    "clustering_sweep": 4,
    "interventions": 5,
    "spread_vis": 6,
}


# --- seeding & caching ------------------------------------------------------


def derive_seed(master: int, *keys: int) -> int:
    """Deterministically derive an independent integer seed from a master seed.

    Args:
        master: Master seed (``cfg["seed"]``).
        *keys: Non-negative integers identifying the stream (experiment id,
            topology index, grid indices...).

    Returns:
        A 32-bit integer seed; distinct key tuples give independent streams.
    """
    ss = np.random.SeedSequence(entropy=master, spawn_key=tuple(int(k) for k in keys))
    return int(ss.generate_state(1, dtype=np.uint32)[0])


def _fmt(v: Any) -> str:
    if isinstance(v, float):
        return f"{v:g}"
    if isinstance(v, (tuple, list)):
        return "-".join(_fmt(x) for x in v)
    return str(v)


def result_path(name: str, params: dict[str, Any], ext: str = "npz") -> Path:
    """File name that encodes an experiment's parameters, e.g.
    ``results/epidemic_curves_N2000_k6_beta0.15_gamma0.1_runs300_seed20261118.npz``."""
    tag = "_".join(f"{k}{_fmt(v)}" for k, v in params.items())
    return RESULTS_DIR / f"{name}_{tag}.{ext}"


def _cached(
    path: Path, params: dict[str, Any], compute: Callable[[], dict[str, np.ndarray]], force: bool
) -> dict[str, Any]:
    """Load ``path`` if present (and not ``force``); otherwise compute and save.

    The parameters are stored inside the archive as JSON under ``"params"``.
    """
    if path.exists() and not force:
        with np.load(path, allow_pickle=False) as f:
            data = {k: f[k] for k in f.files}
        data["params"] = json.loads(str(data["params"]))
        data["cached"] = True
        return data
    data = compute()
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, params=json.dumps(params), **data)
    data["params"] = params
    data["cached"] = False
    return data


def build_networks(cfg: dict[str, Any], k: int | None = None, N: int | None = None) -> dict[str, nx.Graph]:
    """The four topologies for a configuration (one fixed realisation each)."""
    return make_networks(
        N or cfg["N"], k or cfg["k"], cfg["seed"], ws_p=cfg["ws_p"], rgg_periodic=cfg["rgg_periodic"]
    )


# --- statistics ---------------------------------------------------------------


def wilson_interval(successes: int, n: int, level: float = 0.95) -> tuple[float, float]:
    """Wilson score confidence interval for a binomial proportion.

    Args:
        successes: Number of successes.
        n: Number of trials (n > 0).
        level: Confidence level.

    Returns:
        (lower, upper) bounds.
    """
    if n == 0:
        return (np.nan, np.nan)
    z = norm.ppf(0.5 + level / 2)
    p = successes / n
    denom = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def bootstrap_ci(
    x: np.ndarray, rng: np.random.Generator, n_boot: int = 2000, level: float = 0.95
) -> tuple[float, float]:
    """Percentile bootstrap confidence interval for the mean of ``x``.

    Returns (nan, nan) for fewer than two observations.
    """
    x = np.asarray(x, dtype=float)
    if x.size < 2:
        return (np.nan, np.nan)
    means = x[rng.integers(0, x.size, size=(n_boot, x.size))].mean(axis=1)
    a = (1 - level) / 2
    return (float(np.quantile(means, a)), float(np.quantile(means, 1 - a)))


def run_metrics(runs: list[np.ndarray] | np.ndarray) -> dict[str, np.ndarray]:
    """Per-run outcome measures.

    Args:
        runs: List of (T_i, 3) S/I/R fraction arrays, or a padded (n, T, 3) array.

    Returns:
        Dict of arrays (one entry per run): ``attack`` = R(end) - R(0) (fraction
        of all nodes infected during the run, immunised nodes excluded),
        ``peak`` = max_t I(t), ``t_peak`` = first argmax of I(t), ``duration`` =
        number of steps until extinction.
    """
    attack = np.array([r[-1, 2] - r[0, 2] for r in runs])
    peak = np.array([r[:, 1].max() for r in runs])
    t_peak = np.array([int(np.argmax(r[:, 1])) for r in runs])
    duration = np.array([int(np.nonzero(r[:, 1] > 0)[0][-1]) + 1 if r[:, 1].any() else 0 for r in runs])
    return {"attack": attack, "peak": peak, "t_peak": t_peak, "duration": duration}


def summarize(
    metrics: dict[str, np.ndarray],
    threshold: float,
    rng: np.random.Generator,
    n_boot: int = 2000,
    level: float = 0.95,
) -> dict[str, float]:
    """Aggregate per-run metrics into the reported statistics with CIs.

    Args:
        metrics: Output of :func:`run_metrics`.
        threshold: Attack fraction above which a run is a major outbreak.
        rng: Generator for the bootstrap.
        n_boot: Bootstrap resamples.
        level: Confidence level.

    Returns:
        Dict with ``n_runs``, ``n_major``, ``p_outbreak`` (+ ``_lo``/``_hi``),
        and ``final_size``, ``peak``, ``t_peak`` means over major outbreaks
        (+ ``_lo``/``_hi``); NaN when there are no major outbreaks.
    """
    major = metrics["attack"] > threshold
    n, m = major.size, int(major.sum())
    lo, hi = wilson_interval(m, n, level)
    out: dict[str, float] = {"n_runs": n, "n_major": m, "p_outbreak": m / n, "p_outbreak_lo": lo, "p_outbreak_hi": hi}
    for key, src in (("final_size", "attack"), ("peak", "peak"), ("t_peak", "t_peak")):
        x = metrics[src][major].astype(float)
        out[key] = float(x.mean()) if m else np.nan
        out[f"{key}_lo"], out[f"{key}_hi"] = bootstrap_ci(x, rng, n_boot, level)
    return out


# --- experiment 1: epidemic curves ----------------------------------------------


def epidemic_curves(cfg: dict[str, Any], force: bool = False) -> dict[str, Any]:
    """Experiment 1: S/I/R trajectories at fixed (beta, gamma) on each topology.

    Runs ``cfg["n_runs_curves"]`` simulations per topology from a single
    random seed node and stores every trajectory (padded with its final state
    to a common length) so medians/quantiles and ODE comparisons can be
    computed later.

    Saved arrays (per topology ``X``): ``X_runs`` (n_runs, T, 3),
    ``X_mean_k``, ``X_attack``, ``X_peak``, ``X_t_peak``. A companion CSV
    holds the summary statistics, including outbreak probability at every
    cutoff in ``cfg["outbreak_threshold_sensitivity"]``.

    Args:
        cfg: Configuration dict (see :mod:`src.config`).
        force: Recompute even if the results file exists.

    Returns:
        Dict of the saved arrays plus ``"params"`` and ``"summary"`` (DataFrame).
    """
    import pandas as pd

    params = {
        "N": cfg["N"], "k": cfg["k"], "beta": cfg["beta"], "gamma": cfg["gamma"],
        "runs": cfg["n_runs_curves"], "nseed": cfg["n_seed"], "wsp": cfg["ws_p"], "seed": cfg["seed"],
    }
    path = result_path("epidemic_curves", params)

    def compute() -> dict[str, np.ndarray]:
        nets = build_networks(cfg)
        comparison_table(nets, result_path("network_table", {"N": cfg["N"], "k": cfg["k"], "wsp": cfg["ws_p"], "seed": cfg["seed"]}, "csv"))
        out: dict[str, np.ndarray] = {}
        for ti, name in enumerate(TOPOLOGIES):
            runs = run_many(
                nets[name], cfg["beta"], cfg["gamma"], cfg["n_runs_curves"],
                base_seed=derive_seed(cfg["seed"], EXPERIMENT_IDS["epidemic_curves"], ti),
                n_seed=cfg["n_seed"], t_max=cfg["t_max"], n_jobs=cfg["n_jobs"],
            )
            met = run_metrics(runs)
            out[f"{name}_runs"] = pad_runs(runs).astype(np.float32)
            out[f"{name}_mean_k"] = np.array(2 * nets[name].number_of_edges() / nets[name].number_of_nodes())
            out[f"{name}_attack"] = met["attack"]
            out[f"{name}_peak"] = met["peak"]
            out[f"{name}_t_peak"] = met["t_peak"]
        return out

    data = _cached(path, params, compute, force)

    rows = []
    for ti, name in enumerate(TOPOLOGIES):
        met = {"attack": data[f"{name}_attack"], "peak": data[f"{name}_peak"], "t_peak": data[f"{name}_t_peak"]}
        rng = np.random.default_rng(derive_seed(cfg["seed"], EXPERIMENT_IDS["epidemic_curves"], ti, 999))
        row = {"topology": name, **summarize(met, cfg["outbreak_threshold"], rng, cfg["n_bootstrap"], cfg["ci_level"])}
        for c in cfg["outbreak_threshold_sensitivity"]:
            row[f"p_outbreak@{c:g}"] = float(np.mean(met["attack"] > c))
        rows.append(row)
    summary = pd.DataFrame(rows).set_index("topology")
    summary.to_csv(path.with_name(path.stem + "_summary.csv"))
    data["summary"] = summary
    data["path"] = path
    return data


# --- shared helpers for experiments 2-5 ---------------------------------------

#: Transmissibility range spanned by the beta grids of experiments 2 and 3.
#: The grids are uniform in T (not beta) because SIR thresholds are critical
#: values of T (bond percolation); T in [0.02, 0.98] brackets the thresholds of
#: every topology, including the k = 2 graphs of the phase diagram.
T_RANGE: tuple[float, float] = (0.02, 0.98)

#: Theoretical thresholds stored with experiments 2 and 3 (keys of :func:`src.ode.thresholds`).
THRESHOLD_NAMES: tuple[str, ...] = ("homogeneous", "HMF", "QMF", "SIR_HMF", "SIR_NB")

#: Vaccination strategies of experiment 5.
STRATEGIES: tuple[str, ...] = ("random", "degree", "acquaintance")


def transmissibility_grid(n: int) -> np.ndarray:
    """``n`` transmissibility values uniformly spaced over :data:`T_RANGE`."""
    return np.linspace(*T_RANGE, n)


def _threshold_T(G: nx.Graph, gamma: float) -> dict[str, float]:
    """Critical transmissibility T_c of every theoretical threshold (NaN on failure).

    The eigenvalue solvers can fail to converge on degenerate graphs (e.g. the
    forests produced at k = 2), so failures are reported as NaN rather than
    aborting the experiment.
    """
    from src.ode import thresholds

    try:
        th = thresholds(G, gamma)
        return {name: float(th[name]["T_c"]) for name in THRESHOLD_NAMES}
    except Exception:  # noqa: BLE001 - ARPACK non-convergence etc.
        return {name: np.nan for name in THRESHOLD_NAMES}


def _metric_arrays(shape: tuple[int, ...]) -> dict[str, np.ndarray]:
    return {"attack": np.empty(shape), "peak": np.empty(shape), "t_peak": np.empty(shape, dtype=np.int64)}


def _store(arrays: dict[str, np.ndarray], idx: tuple[int, ...], runs: list[np.ndarray]) -> None:
    met = run_metrics(runs)
    for key in arrays:
        arrays[key][idx] = met[key]


def _cell_summary(data: dict[str, Any], idx: tuple[int, ...], cfg: dict[str, Any], exp: str) -> dict[str, float]:
    """:func:`summarize` for one grid cell of a stored (..., n_runs) metric array."""
    met = {k: data[k][idx] for k in ("attack", "peak", "t_peak")}
    rng = np.random.default_rng(derive_seed(cfg["seed"], EXPERIMENT_IDS[exp], *idx, 999))
    out = summarize(met, cfg["outbreak_threshold"], rng, cfg["n_bootstrap"], cfg["ci_level"])
    out["mean_attack_all"] = float(met["attack"].mean())  # unconditional mean (incl. minor outbreaks)
    return out


def _save_summary(rows: list[dict[str, Any]], path: Path, data: dict[str, Any]) -> None:
    import pandas as pd

    summary = pd.DataFrame(rows)
    summary.to_csv(path.with_name(path.stem + "_summary.csv"), index=False)
    data["summary"] = summary
    data["path"] = path


# --- experiment 2: threshold sweep ----------------------------------------------


def threshold_sweep(cfg: dict[str, Any], force: bool = False) -> dict[str, Any]:
    """Experiment 2: outbreak probability and size vs. transmission on each topology.

    For each topology (fixed N, k) sweep ``cfg["n_beta_sweep"]`` values of
    beta, chosen so the transmissibility T is uniform on :data:`T_RANGE`, at
    fixed gamma, with ``cfg["n_runs_sweep"]`` runs per point. The empirical
    threshold (where the outbreak probability rises from zero) is compared to
    the theoretical thresholds of :func:`src.ode.thresholds`, stored as
    critical transmissibilities.

    Saved arrays: ``beta``, ``T`` (n_beta,); ``attack``, ``peak``, ``t_peak``
    (n_topo, n_beta, n_runs); ``mean_k`` (n_topo,); ``Tc_<name>`` (n_topo,)
    for each name in :data:`THRESHOLD_NAMES`. A companion ``_summary.csv``
    holds one row per (topology, beta) with :func:`summarize` statistics.

    Returns:
        Dict of the saved arrays plus ``"params"``, ``"path"`` and ``"summary"`` (DataFrame).
    """
    from src.simulate import beta_from_transmissibility, to_adjacency

    T = transmissibility_grid(cfg["n_beta_sweep"])
    betas = np.asarray(beta_from_transmissibility(T, cfg["gamma"]))
    params = {
        "N": cfg["N"], "k": cfg["k"], "gamma": cfg["gamma"], "nbeta": cfg["n_beta_sweep"],
        "runs": cfg["n_runs_sweep"], "nseed": cfg["n_seed"], "wsp": cfg["ws_p"], "seed": cfg["seed"],
    }
    path = result_path("threshold_sweep", params)
    eid = EXPERIMENT_IDS["threshold_sweep"]

    def compute() -> dict[str, np.ndarray]:
        nets = build_networks(cfg)
        arr = _metric_arrays((len(TOPOLOGIES), betas.size, cfg["n_runs_sweep"]))
        tc = {name: np.empty(len(TOPOLOGIES)) for name in THRESHOLD_NAMES}
        mean_k = np.empty(len(TOPOLOGIES))
        for ti, topo in enumerate(TOPOLOGIES):
            G = nets[topo]
            A = to_adjacency(G)
            mean_k[ti] = 2 * G.number_of_edges() / G.number_of_nodes()
            for name, v in _threshold_T(G, cfg["gamma"]).items():
                tc[name][ti] = v
            for bi, b in enumerate(betas):
                runs = run_many(
                    A, float(b), cfg["gamma"], cfg["n_runs_sweep"], base_seed=derive_seed(cfg["seed"], eid, ti, bi),
                    n_seed=cfg["n_seed"], t_max=cfg["t_max"], n_jobs=cfg["n_jobs"],
                )
                _store(arr, (ti, bi), runs)
        return {"beta": betas, "T": T, "mean_k": mean_k, **arr, **{f"Tc_{n}": v for n, v in tc.items()}}

    data = _cached(path, params, compute, force)
    rows = [
        {"topology": topo, "beta": float(data["beta"][bi]), "T": float(data["T"][bi]),
         **_cell_summary(data, (ti, bi), cfg, "threshold_sweep")}
        for ti, topo in enumerate(TOPOLOGIES) for bi in range(data["beta"].size)
    ]
    _save_summary(rows, path, data)
    return data


# --- experiment 3: phase diagram ------------------------------------------------


def phase_diagram(cfg: dict[str, Any], force: bool = False) -> dict[str, Any]:
    """Experiment 3: outbreak probability over (mean degree k, transmissibility T).

    For each topology and each k in ``cfg["phase_k_values"]`` a network is
    built (same master seed), and ``cfg["n_beta_phase"]`` beta values uniform
    in T over :data:`T_RANGE` are simulated with ``cfg["n_runs_phase"]`` runs
    each: the proposal's "phase diagram mapping outbreak probability as a
    function of network connectivity and transmission efficiency".

    Saved arrays: ``k_values`` (n_k,), ``beta``, ``T`` (n_beta,); ``attack``,
    ``peak``, ``t_peak`` (n_topo, n_k, n_beta, n_runs); ``mean_k``,
    ``Tc_<name>`` (n_topo, n_k). The ``_summary.csv`` has one row per cell.

    Returns:
        Dict of the saved arrays plus ``"params"``, ``"path"`` and ``"summary"`` (DataFrame).
    """
    from src.simulate import beta_from_transmissibility, to_adjacency

    k_values = np.asarray(cfg["phase_k_values"], dtype=int)
    T = transmissibility_grid(cfg["n_beta_phase"])
    betas = np.asarray(beta_from_transmissibility(T, cfg["gamma"]))
    params = {
        "N": cfg["N"], "k": tuple(int(k) for k in k_values), "gamma": cfg["gamma"], "nbeta": cfg["n_beta_phase"],
        "runs": cfg["n_runs_phase"], "nseed": cfg["n_seed"], "wsp": cfg["ws_p"], "seed": cfg["seed"],
    }
    path = result_path("phase_diagram", params)
    eid = EXPERIMENT_IDS["phase_diagram"]

    def compute() -> dict[str, np.ndarray]:
        nt, nk = len(TOPOLOGIES), k_values.size
        arr = _metric_arrays((nt, nk, betas.size, cfg["n_runs_phase"]))
        tc = {name: np.empty((nt, nk)) for name in THRESHOLD_NAMES}
        mean_k = np.empty((nt, nk))
        for ki, k in enumerate(k_values):
            nets = build_networks(cfg, k=int(k))
            for ti, topo in enumerate(TOPOLOGIES):
                G = nets[topo]
                A = to_adjacency(G)
                mean_k[ti, ki] = 2 * G.number_of_edges() / G.number_of_nodes()
                for name, v in _threshold_T(G, cfg["gamma"]).items():
                    tc[name][ti, ki] = v
                for bi, b in enumerate(betas):
                    runs = run_many(
                        A, float(b), cfg["gamma"], cfg["n_runs_phase"],
                        base_seed=derive_seed(cfg["seed"], eid, ti, ki, bi),
                        n_seed=cfg["n_seed"], t_max=cfg["t_max"], n_jobs=cfg["n_jobs"],
                    )
                    _store(arr, (ti, ki, bi), runs)
        return {"k_values": k_values, "beta": betas, "T": T, "mean_k": mean_k, **arr,
                **{f"Tc_{n}": v for n, v in tc.items()}}

    data = _cached(path, params, compute, force)
    rows = [
        {"topology": topo, "k": int(k), "beta": float(data["beta"][bi]), "T": float(data["T"][bi]),
         **_cell_summary(data, (ti, ki, bi), cfg, "phase_diagram")}
        for ti, topo in enumerate(TOPOLOGIES)
        for ki, k in enumerate(data["k_values"])
        for bi in range(data["beta"].size)
    ]
    _save_summary(rows, path, data)
    return data


# --- experiment 4: clustering sweep -----------------------------------------------


def _mean_path_length(G: nx.Graph, rng: np.random.Generator, n_sources: int = 100) -> float:
    """Mean shortest-path length within the giant component, estimated by BFS
    from ``n_sources`` random sources (exact when the component is smaller)."""
    from scipy.sparse.csgraph import shortest_path

    giant = max(nx.connected_components(G), key=len)
    H = nx.convert_node_labels_to_integers(G.subgraph(giant))
    A = nx.to_scipy_sparse_array(H, format="csr")
    n = A.shape[0]
    src = rng.choice(n, size=min(n_sources, n), replace=False)
    d = shortest_path(A, unweighted=True, directed=False, indices=src)
    return float(d[d > 0].mean())


def clustering_sweep(cfg: dict[str, Any], force: bool = False) -> dict[str, Any]:
    """Experiment 4: effect of clustering via the Watts-Strogatz rewiring probability.

    ``cfg["clustering_p_values"]`` rewiring probabilities log-spaced on
    [1e-3, 1] interpolate between a highly clustered ring lattice and a
    random graph at fixed N and k. For each p one WS network is built; its
    average clustering C(p) and mean path length L(p) are measured (plus the
    p = 0 references C0, L0), and ``cfg["n_runs_clustering"]`` epidemics are
    run at the default (beta, gamma).

    Saved arrays: ``p`` (n_p,), ``clustering``, ``path_length``, ``mean_k``,
    ``Tc_SIR_NB`` (n_p,), scalars ``C0``, ``L0``, and ``attack``, ``peak``,
    ``t_peak`` (n_p, n_runs). The ``_summary.csv`` has one row per p.

    Returns:
        Dict of the saved arrays plus ``"params"``, ``"path"`` and ``"summary"`` (DataFrame).
    """
    from src.networks import make_network
    from src.simulate import to_adjacency

    p_values = np.logspace(-3, 0, cfg["clustering_p_values"])
    params = {
        "N": cfg["N"], "k": cfg["k"], "beta": cfg["beta"], "gamma": cfg["gamma"], "np": p_values.size,
        "runs": cfg["n_runs_clustering"], "nseed": cfg["n_seed"], "seed": cfg["seed"],
    }
    path = result_path("clustering_sweep", params)
    eid = EXPERIMENT_IDS["clustering_sweep"]

    def compute() -> dict[str, np.ndarray]:
        n = p_values.size
        arr = _metric_arrays((n, cfg["n_runs_clustering"]))
        C, L, mk, tc = np.empty(n), np.empty(n), np.empty(n), np.empty(n)
        ring = make_network("WS", cfg["N"], cfg["k"], derive_seed(cfg["seed"], eid, 0), ws_p=0.0)
        rng = np.random.default_rng(derive_seed(cfg["seed"], eid, 0, 1))
        C0, L0 = nx.average_clustering(ring), _mean_path_length(ring, rng)
        for pi, p in enumerate(p_values):
            G = make_network("WS", cfg["N"], cfg["k"], derive_seed(cfg["seed"], eid, pi + 1), ws_p=float(p))
            C[pi] = nx.average_clustering(G)
            L[pi] = _mean_path_length(G, rng)
            mk[pi] = 2 * G.number_of_edges() / G.number_of_nodes()
            tc[pi] = _threshold_T(G, cfg["gamma"])["SIR_NB"]
            runs = run_many(
                to_adjacency(G), cfg["beta"], cfg["gamma"], cfg["n_runs_clustering"],
                base_seed=derive_seed(cfg["seed"], eid, pi + 1, 2),
                n_seed=cfg["n_seed"], t_max=cfg["t_max"], n_jobs=cfg["n_jobs"],
            )
            _store(arr, (pi,), runs)
        return {"p": p_values, "clustering": C, "path_length": L, "mean_k": mk, "Tc_SIR_NB": tc,
                "C0": np.array(C0), "L0": np.array(L0), **arr}

    data = _cached(path, params, compute, force)
    C0, L0 = float(data["C0"]), float(data["L0"])
    rows = [
        {"p": float(data["p"][pi]), "clustering": float(data["clustering"][pi]),
         "C_over_C0": float(data["clustering"][pi]) / C0,
         "path_length": float(data["path_length"][pi]), "L_over_L0": float(data["path_length"][pi]) / L0,
         "Tc_SIR_NB": float(data["Tc_SIR_NB"][pi]), **_cell_summary(data, (pi,), cfg, "clustering_sweep")}
        for pi in range(data["p"].size)
    ]
    _save_summary(rows, path, data)
    return data


# --- experiment 5: interventions (vaccination) --------------------------------------


def random_immunization(rng: np.random.Generator, N: int, n: int) -> np.ndarray:
    """``n`` nodes chosen uniformly at random (no network knowledge)."""
    return rng.choice(N, size=n, replace=False)


def acquaintance_immunization(rng: np.random.Generator, indptr: np.ndarray, indices: np.ndarray, n: int) -> np.ndarray:
    """Acquaintance immunisation (Cohen, Havlin and ben-Avraham, PRL 91, 247901, 2003).

    Repeatedly pick a uniformly random node and immunise one of its neighbours
    chosen at random, until ``n`` distinct nodes are immune. Neighbours are
    reached with probability proportional to degree, so hubs are preferentially
    hit using only local information.
    """
    N = indptr.size - 1
    deg = np.diff(indptr)
    n = min(n, int(np.count_nonzero(deg)))  # only non-isolated nodes can be reached
    chosen = np.zeros(N, dtype=bool)
    count = 0
    while count < n:
        for v in rng.integers(0, N, size=2 * (n - count) + 8):
            if deg[v] == 0:
                continue
            u = indices[indptr[v] + rng.integers(deg[v])]
            if not chosen[u]:
                chosen[u] = True
                count += 1
                if count == n:
                    break
    return np.flatnonzero(chosen)


def degree_immunization(G: nx.Graph, n: int, rng: np.random.Generator) -> np.ndarray:
    """The ``n`` highest-degree nodes (global knowledge); ties broken at random."""
    deg = np.array([d for _, d in sorted(G.degree())])
    order = np.lexsort((rng.permutation(deg.size), -deg))
    return order[:n]


def interventions(cfg: dict[str, Any], force: bool = False) -> dict[str, Any]:
    """Experiment 5: pre-emptive vaccination strategies on each topology.

    For each topology, strategy in :data:`STRATEGIES` (random, highest-degree
    targeted, acquaintance) and coverage c in ``cfg["coverage_values"]``, a
    fraction c of nodes is placed in R at t = 0 and ``cfg["n_runs_intervention"]``
    epidemics are run at the default (beta, gamma). Random and acquaintance
    immunisation are re-drawn in every run; degree targeting is deterministic
    for a given graph. The attack fraction excludes immunised nodes.

    Saved arrays: ``coverage`` (n_cov,), ``mean_k`` (n_topo,), ``attack``,
    ``peak``, ``t_peak`` (n_topo, n_strategy, n_cov, n_runs). The
    ``_summary.csv`` has one row per (topology, strategy, coverage).

    Returns:
        Dict of the saved arrays plus ``"params"``, ``"path"`` and ``"summary"`` (DataFrame).
    """
    from functools import partial

    from src.simulate import to_adjacency

    cov = np.asarray(cfg["coverage_values"], dtype=float)
    params = {
        "N": cfg["N"], "k": cfg["k"], "beta": cfg["beta"], "gamma": cfg["gamma"], "cov": tuple(cov.tolist()),
        "runs": cfg["n_runs_intervention"], "nseed": cfg["n_seed"], "wsp": cfg["ws_p"], "seed": cfg["seed"],
    }
    path = result_path("interventions", params)
    eid = EXPERIMENT_IDS["interventions"]

    def compute() -> dict[str, np.ndarray]:
        nets = build_networks(cfg)
        arr = _metric_arrays((len(TOPOLOGIES), len(STRATEGIES), cov.size, cfg["n_runs_intervention"]))
        mean_k = np.empty(len(TOPOLOGIES))
        for ti, topo in enumerate(TOPOLOGIES):
            G = nets[topo]
            A = to_adjacency(G)
            N = A.shape[0]
            mean_k[ti] = 2 * G.number_of_edges() / N
            for si, strat in enumerate(STRATEGIES):
                for ci, c in enumerate(cov):
                    n_imm = int(round(c * N))
                    if n_imm == 0:
                        immune = None
                    elif strat == "random":
                        immune = partial(random_immunization, N=N, n=n_imm)
                    elif strat == "acquaintance":
                        immune = partial(acquaintance_immunization, indptr=A.indptr, indices=A.indices, n=n_imm)
                    else:
                        tie_rng = np.random.default_rng(derive_seed(cfg["seed"], eid, ti, 99))
                        immune = degree_immunization(G, n_imm, tie_rng)
                    runs = run_many(
                        A, cfg["beta"], cfg["gamma"], cfg["n_runs_intervention"],
                        # coverage 0 is the same condition for every strategy: share its runs
                        base_seed=derive_seed(cfg["seed"], eid, ti, si if n_imm else 0, ci),
                        n_seed=cfg["n_seed"], t_max=cfg["t_max"], immune=immune, n_jobs=cfg["n_jobs"],
                    )
                    _store(arr, (ti, si, ci), runs)
        return {"coverage": cov, "mean_k": mean_k, **arr}

    data = _cached(path, params, compute, force)
    rows = [
        {"topology": topo, "strategy": strat, "coverage": float(c),
         **_cell_summary(data, (ti, si, ci), cfg, "interventions")}
        for ti, topo in enumerate(TOPOLOGIES)
        for si, strat in enumerate(STRATEGIES)
        for ci, c in enumerate(data["coverage"])
    ]
    _save_summary(rows, path, data)
    return data


# --- visualisation run: spatial spread on a small RGG --------------------------------


def spread_vis(cfg: dict[str, Any], force: bool = False, max_tries: int = 200, min_attack: float = 0.3) -> dict[str, Any]:
    """One recorded epidemic on a small random geometric graph for the
    spatial-propagation figures (Figure 7, the GIF and the PyVis page).

    A periodic RGG with ``cfg["n_vis"]`` nodes and mean degree ``cfg["k"]``
    is built; the single seed node is the one closest to the centre of the
    unit square, so the outbreak visibly radiates outward. Runs at the
    default (beta, gamma) are drawn from independent derived seeds until one
    infects more than ``min_attack`` of the nodes (a *typical major
    outbreak*, not a minor one dying out at once); its full state history is
    stored. The chosen attempt index is saved, so the selection is
    reproducible and transparent.

    Saved arrays: ``pos`` (n, 2), ``edges`` (m, 2), ``states`` (T, n) int8
    with 0/1/2 = S/I/R, ``frac`` (T, 3), ``seed_node``, ``attempt``.

    Returns:
        Dict of the saved arrays plus ``"params"``, ``"path"``, ``"cached"``
        and ``"summary"`` (one-row DataFrame).
    """
    import pandas as pd

    from src.networks import make_network
    from src.simulate import run_sir

    params = {
        "N": cfg["n_vis"], "k": cfg["k"], "beta": cfg["beta"], "gamma": cfg["gamma"],
        "minattack": min_attack, "seed": cfg["seed"],
    }
    path = result_path("spread_vis", params)
    eid = EXPERIMENT_IDS["spread_vis"]

    def compute() -> dict[str, np.ndarray]:
        G = make_network("RGG", cfg["n_vis"], cfg["k"], derive_seed(cfg["seed"], eid, 0), rgg_periodic=cfg["rgg_periodic"])
        pos = np.array([G.nodes[i]["pos"] for i in range(G.number_of_nodes())])
        # seed at the node nearest the centre, restricted to the giant component
        giant = np.array(sorted(max(nx.connected_components(G), key=len)))
        seed_node = int(giant[np.argmin(np.sum((pos[giant] - 0.5) ** 2, axis=1))])
        for attempt in range(max_tries):
            frac, states = run_sir(
                G, cfg["beta"], cfg["gamma"], rng=derive_seed(cfg["seed"], eid, 1, attempt),
                t_max=cfg["t_max"], seeds=[seed_node], record_states=True,
            )
            if frac[-1, 2] - frac[0, 2] > min_attack:
                break
        else:
            raise RuntimeError(f"no run with attack > {min_attack} in {max_tries} attempts")
        return {"pos": pos, "edges": np.array(G.edges(), dtype=np.int64).reshape(-1, 2), "states": states,
                "frac": frac, "seed_node": np.array(seed_node), "attempt": np.array(attempt)}

    data = _cached(path, params, compute, force)
    frac = data["frac"]
    data["summary"] = pd.DataFrame([{
        "nodes": data["pos"].shape[0], "edges": data["edges"].shape[0], "seed_node": int(data["seed_node"]),
        "attempt": int(data["attempt"]), "steps": frac.shape[0] - 1, "attack": float(frac[-1, 2] - frac[0, 2]),
        "peak": float(frac[:, 1].max()), "t_peak": int(np.argmax(frac[:, 1])),
    }])
    data["path"] = path
    return data
