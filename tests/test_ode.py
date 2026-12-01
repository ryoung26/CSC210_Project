"""Tests for the mean-field ODE and its agreement with the stochastic simulator."""

from __future__ import annotations

import networkx as nx
import numpy as np
import pytest

from src.ode import (
    basic_reproduction_number,
    final_size,
    prob_to_rate,
    rate_to_prob,
    solve_sir_ode,
    thresholds,
)
from src.simulate import pad_runs, run_many


def test_rate_mapping_roundtrip():
    for p in (0.0, 0.01, 0.1, 0.5, 0.9):
        assert rate_to_prob(prob_to_rate(p)) == pytest.approx(p)
    assert prob_to_rate(0.1) == pytest.approx(-np.log(0.9))


def test_ode_conserves_and_matches_final_size():
    sol = solve_sir_ode(beta=0.01, gamma=0.1, mean_k=25, i0=1e-3, t_max=600)
    assert np.allclose(sol[:, 1:].sum(axis=1), 1.0, atol=1e-9)
    R0 = basic_reproduction_number(0.01, 0.1, 25)
    assert sol[-1, 3] == pytest.approx(final_size(R0, i0=1e-3), abs=1e-6)


def test_final_size_limits():
    assert final_size(0.8) == 0.0
    z = final_size(2.0)  # classic value z = 1 - exp(-2 z) -> 0.7968
    assert z == pytest.approx(0.796812, abs=1e-6)
    assert z == pytest.approx(1 - np.exp(-2 * z), abs=1e-12)
    # vaccination: R0 s0 < 1 -> no outbreak
    assert final_size(2.0, r0=0.6) == 0.0


def test_ode_below_threshold_no_epidemic():
    # R0 < 1 -> final size stays O(i0)
    sol = solve_sir_ode(beta=0.002, gamma=0.1, mean_k=6, i0=1e-3, t_max=1000)
    assert sol[-1, 3] < 0.01


def test_complete_graph_matches_ode():
    """On K_N the mean stochastic curve approaches the homogeneous ODE.

    Setup: N = 1000, R0 = 2.5 (mean-field), gamma = 0.1, 1% initially
    infected to suppress early-time stochastic delays. The residual
    difference is the O(gamma) discretisation effect documented in
    ``src/ode.py`` (simulation R0 larger by gamma_rate/gamma = 1.054).
    """
    N, gamma, R0 = 1000, 0.1, 2.5
    k = N - 1
    beta = float(rate_to_prob(R0 * prob_to_rate(gamma) / k))
    G = nx.complete_graph(N)
    runs = run_many(G, beta, gamma, n_runs=40, base_seed=99, n_seed=10, n_jobs=1)
    sim = pad_runs(runs, length=400).mean(axis=0)
    ode = solve_sir_ode(beta, gamma, k, i0=10 / N, t_max=399)[:, 1:]

    # final size within 3 percentage points (analytic ODE value ~0.89)
    assert sim[-1, 2] == pytest.approx(ode[-1, 2], abs=0.03)
    # whole trajectories close: mean absolute error over time per compartment
    mae = np.abs(sim - ode).mean(axis=0)
    assert np.all(mae < 0.02), mae
    # epidemic peak height within 3 percentage points
    assert sim[:, 1].max() == pytest.approx(ode[:, 1].max(), abs=0.03)


def test_thresholds_ordering_on_er():
    G = nx.erdos_renyi_graph(3000, 6 / 2999, seed=1)
    th = thresholds(G, gamma=0.1)
    # On ER: T_c(HMF SIR) ~ 1/<k> and the non-backtracking estimate agrees.
    assert th["SIR_HMF"]["native"] == pytest.approx(1 / 6, rel=0.05)
    assert th["SIR_NB"]["native"] == pytest.approx(th["SIR_HMF"]["native"], rel=0.05)
    for v in th.values():
        assert 0 < v["beta_c"] < 1 and 0 < v["T_c"] < 1
