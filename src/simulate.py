"""Stochastic discrete-time SIR dynamics on a static contact network.

Model (synchronous update; one call to the update = one time step)
-----------------------------------------------------------------
Each node is in state 0 = S (susceptible), 1 = I (infected) or 2 = R
(recovered / removed). Given the state vector x(t):

* a susceptible node with m(t) infected neighbours becomes infected with
  probability ``1 - (1 - beta)**m(t)``, i.e. each infected neighbour transmits
  independently with per-step probability ``beta``;
* an infected node recovers with probability ``gamma``;
* all transitions are decided from x(t) and applied simultaneously, giving
  x(t + 1). A node infected at step t can therefore recover at t + 1 at the
  earliest, so the infectious period is geometric with mean 1/gamma steps.

The infected-neighbour count is computed for all nodes at once as the sparse
matrix-vector product ``m = A @ 1[x == I]``.

The per-edge transmissibility (probability that an infected node infects a
given susceptible neighbour before recovering, ignoring competition from
other infected neighbours) is ``T = beta / (1 - (1 - beta)(1 - gamma))``; see
:func:`transmissibility`.

Randomness
----------
Every stochastic function takes an explicit :class:`numpy.random.Generator`
(or an integer seed). :func:`run_many` derives one independent child seed per
run from ``base_seed`` with :class:`numpy.random.SeedSequence`, so results are
reproducible and do not depend on the number of parallel workers.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Union

import networkx as nx
import numpy as np
import scipy.sparse as sp
from joblib import Parallel, delayed

S, I, R = 0, 1, 2

GraphLike = Union[nx.Graph, sp.sparray, sp.spmatrix]
RngLike = Union[np.random.Generator, int, None]
ImmuneSpec = Union[Sequence[int], np.ndarray, Callable[[np.random.Generator], np.ndarray], None]


def to_adjacency(G: GraphLike) -> sp.csr_array:
    """Return the CSR adjacency matrix of ``G`` (nodes must be labelled 0..N-1).

    A sparse matrix is passed through (converted to CSR) unchanged, so callers
    running many simulations on one graph can build it once.
    """
    if isinstance(G, nx.Graph):
        n = G.number_of_nodes()
        if set(G.nodes) != set(range(n)):
            raise ValueError("graph nodes must be labelled 0..N-1 (use nx.convert_node_labels_to_integers)")
        return nx.to_scipy_sparse_array(G, nodelist=range(n), format="csr", dtype=np.float64)
    return sp.csr_array(G, dtype=np.float64)


def transmissibility(beta: float, gamma: float) -> float:
    """Per-edge transmissibility T of the discrete-time synchronous model.

    An infected node transmits to a fixed susceptible neighbour in its first
    infectious step with probability beta; if it does not, it survives the
    recovery draw with probability 1 - gamma and tries again. Hence
    ``T = sum_{n>=0} beta [(1-beta)(1-gamma)]^n = beta / (1 - (1-beta)(1-gamma))``.
    SIR on a network is equivalent to bond percolation with occupation
    probability T (Newman, PRE 66, 016128, 2002), so epidemic thresholds are
    most naturally expressed as critical values of T.

    Args:
        beta: Per-step transmission probability, 0 <= beta <= 1.
        gamma: Per-step recovery probability, 0 < gamma <= 1 (or beta > 0).

    Returns:
        T in [0, 1].
    """
    denom = 1.0 - (1.0 - beta) * (1.0 - gamma)
    return 0.0 if denom == 0 else beta / denom


def beta_from_transmissibility(T: float | np.ndarray, gamma: float) -> float | np.ndarray:
    """Inverse of :func:`transmissibility`: the beta giving transmissibility T.

    Solving ``T = beta / (1 - (1-beta)(1-gamma))`` gives
    ``beta = T gamma / (1 - T (1 - gamma))``.
    """
    T = np.asarray(T, dtype=float)
    out = T * gamma / (1.0 - T * (1.0 - gamma))
    return float(out) if out.ndim == 0 else out


def _resolve_immune(immune: ImmuneSpec, rng: np.random.Generator) -> np.ndarray:
    if immune is None:
        return np.empty(0, dtype=np.int64)
    if callable(immune):
        immune = immune(rng)
    return np.unique(np.asarray(immune, dtype=np.int64))


def run_sir(
    G: GraphLike,
    beta: float,
    gamma: float,
    n_seed: int = 1,
    rng: RngLike = None,
    t_max: int = 1000,
    immune: ImmuneSpec = None,
    seeds: Sequence[int] | np.ndarray | None = None,
    record_states: bool = False,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Simulate one stochastic SIR epidemic with synchronous discrete-time updates.

    Args:
        G: Contact network (networkx graph with nodes 0..N-1, or its sparse
            adjacency matrix).
        beta: Per-contact, per-step transmission probability.
        gamma: Per-step recovery probability.
        n_seed: Number of initially infected nodes, drawn uniformly without
            replacement from the nodes that are *not* immune.
        rng: :class:`numpy.random.Generator` or integer seed. ``None`` uses
            fresh OS entropy (not reproducible; pass a seed for research runs).
        t_max: Maximum number of steps; the simulation stops earlier as soon as
            no infected nodes remain.
        immune: Nodes placed in state R at t = 0 (vaccination). Either an
            array of node indices, or a callable ``f(rng) -> indices`` that is
            evaluated with this run's generator (for randomised strategies).
            Note that immune nodes are therefore included in the R fraction;
            the number actually infected is ``R(end) - R(0)``.
        seeds: Explicit initially infected nodes (overrides ``n_seed``). They
            must not be immune.
        record_states: If True also return the full state history.

    Returns:
        ``frac`` - float array of shape (T, 3); row t holds the S, I, R
        fractions at time t (row 0 is the initial condition, T - 1 <= t_max).
        If ``record_states`` is True, returns ``(frac, states)`` where
        ``states`` is an int8 array of shape (T, N).
    """
    if not (0.0 <= beta <= 1.0 and 0.0 <= gamma <= 1.0):
        raise ValueError("beta and gamma must be probabilities in [0, 1]")
    rng = np.random.default_rng(rng)
    A = to_adjacency(G)
    N = A.shape[0]

    x = np.zeros(N, dtype=np.int8)
    imm = _resolve_immune(immune, rng)
    x[imm] = R
    if seeds is None:
        candidates = np.flatnonzero(x == S)
        if n_seed > candidates.size:
            raise ValueError(f"cannot seed {n_seed} infections among {candidates.size} susceptible nodes")
        seeds = rng.choice(candidates, size=n_seed, replace=False)
    else:
        seeds = np.asarray(seeds, dtype=np.int64)
        if np.any(x[seeds] != S):
            raise ValueError("explicit seeds must be susceptible (not immune)")
    x[seeds] = I

    # log(1 - beta); p_inf = 1 - exp(m log(1-beta)) computed stably via expm1.
    log_escape = np.log1p(-beta) if beta < 1.0 else -np.inf

    def fractions(state: np.ndarray) -> np.ndarray:
        return np.bincount(state, minlength=3)[:3] / N

    history = [fractions(x)]
    states = [x.copy()] if record_states else None

    for _ in range(t_max):
        infected = x == I
        if not infected.any():
            break
        m = A @ infected.astype(np.float64)  # number of infected neighbours
        at_risk = np.flatnonzero((x == S) & (m > 0))
        p_inf = -np.expm1(m[at_risk] * log_escape)
        new_inf = at_risk[rng.random(at_risk.size) < p_inf]
        inf_idx = np.flatnonzero(infected)
        new_rec = inf_idx[rng.random(inf_idx.size) < gamma]
        # synchronous: both sets were computed from x(t); apply together.
        x[new_inf] = I
        x[new_rec] = R
        history.append(fractions(x))
        if record_states:
            states.append(x.copy())

    frac = np.vstack(history)
    if record_states:
        return frac, np.vstack(states).astype(np.int8)
    return frac


def _run_chunk(
    A: sp.csr_array,
    beta: float,
    gamma: float,
    seeds: list[np.random.SeedSequence],
    kwargs: dict,
) -> list[np.ndarray]:
    return [run_sir(A, beta, gamma, rng=np.random.default_rng(s), **kwargs) for s in seeds]


def run_many(
    G: GraphLike,
    beta: float,
    gamma: float,
    n_runs: int,
    base_seed: int,
    n_seed: int = 1,
    t_max: int = 1000,
    immune: ImmuneSpec = None,
    n_jobs: int = -1,
) -> list[np.ndarray]:
    """Run ``n_runs`` independent SIR simulations in parallel (joblib).

    Run ``i`` uses the generator ``default_rng(SeedSequence(base_seed).spawn(n_runs)[i])``,
    so the output is identical for any ``n_jobs``. Runs are grouped into one
    chunk per worker to amortise process start-up cost.

    Args:
        G: Contact network or its sparse adjacency matrix.
        beta: Per-step transmission probability.
        gamma: Per-step recovery probability.
        n_runs: Number of independent realisations.
        base_seed: Master seed for this batch of runs.
        n_seed: Initially infected nodes per run.
        t_max: Maximum steps per run.
        immune: As in :func:`run_sir`; a callable is re-evaluated in every run
            with that run's generator (it must be picklable, e.g. a top-level
            function or :func:`functools.partial`).
        n_jobs: joblib worker count (-1 = all cores, 1 = serial).

    Returns:
        List of ``n_runs`` arrays of shape (T_i, 3), in run order. Lengths
        differ between runs; use :func:`pad_runs` to stack them.
    """
    A = to_adjacency(G)
    child = np.random.SeedSequence(base_seed).spawn(n_runs)
    kwargs = dict(n_seed=n_seed, t_max=t_max, immune=immune)
    if n_jobs == 1 or n_runs < 8:
        return _run_chunk(A, beta, gamma, child, kwargs)
    n_workers = Parallel(n_jobs=n_jobs)._effective_n_jobs()
    n_chunks = min(n_runs, 4 * n_workers)
    bounds = np.linspace(0, n_runs, n_chunks + 1).astype(int)
    chunks = Parallel(n_jobs=n_jobs)(
        delayed(_run_chunk)(A, beta, gamma, child[a:b], kwargs) for a, b in zip(bounds[:-1], bounds[1:])
    )
    return [run for chunk in chunks for run in chunk]


def pad_runs(runs: Sequence[np.ndarray], length: int | None = None) -> np.ndarray:
    """Stack variable-length runs into one array by holding the final state.

    After extinction (I = 0) the state no longer changes, so repeating the
    last row is exact, not an approximation.

    Args:
        runs: Sequence of (T_i, 3) arrays from :func:`run_sir`.
        length: Output length; defaults to the longest run. Longer runs are
            truncated.

    Returns:
        Array of shape (n_runs, length, 3).
    """
    length = max(r.shape[0] for r in runs) if length is None else length
    out = np.empty((len(runs), length, 3))
    for i, r in enumerate(runs):
        n = min(r.shape[0], length)
        out[i, :n] = r[:n]
        out[i, n:] = r[n - 1]
    return out
