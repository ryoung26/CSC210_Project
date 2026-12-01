"""Validation tests for the stochastic SIR simulator (``src/simulate.py``)."""

from __future__ import annotations

import networkx as nx
import numpy as np
import pytest

from src.networks import make_networks
from src.simulate import (
    beta_from_transmissibility,
    pad_runs,
    run_many,
    run_sir,
    transmissibility,
)

N_SMALL = 400


@pytest.fixture(scope="module")
def nets() -> dict[str, nx.Graph]:
    return make_networks(N_SMALL, 6, seed=12345)


# --- required checks ------------------------------------------------------


@pytest.mark.parametrize("topo", ["ER", "WS", "BA", "RGG"])
def test_beta_zero_no_spread(nets, topo):
    """beta = 0: nobody besides the seeds is ever infected."""
    for seed in range(20):
        frac = run_sir(nets[topo], beta=0.0, gamma=0.1, n_seed=3, rng=seed)
        assert np.allclose(frac[:, 0], 1 - 3 / N_SMALL)  # S never changes
        assert frac[-1, 2] == pytest.approx(3 / N_SMALL)


def test_gamma_one_tiny_beta_dies_immediately(nets):
    """gamma = 1 and beta ~ 0: the seed recovers after one step, no spread."""
    for seed in range(50):
        frac = run_sir(nets["BA"], beta=1e-9, gamma=1.0, rng=seed)
        assert frac.shape[0] == 2  # t = 0 and t = 1 only
        assert frac[1, 1] == 0.0
        assert frac[-1, 2] == pytest.approx(1 / N_SMALL)


@pytest.mark.parametrize("topo", ["ER", "WS", "BA", "RGG"])
def test_conservation(nets, topo):
    """S + I + R = 1 at every step, also with immunised nodes."""
    imm = np.arange(0, N_SMALL, 7)
    for seed in range(10):
        frac = run_sir(nets[topo], beta=0.15, gamma=0.1, n_seed=2, rng=seed, immune=imm)
        assert np.allclose(frac.sum(axis=1), 1.0, atol=1e-12)


def test_same_seed_identical(nets):
    a = run_sir(nets["ER"], 0.1, 0.1, rng=7)
    b = run_sir(nets["ER"], 0.1, 0.1, rng=7)
    np.testing.assert_array_equal(a, b)
    c = run_sir(nets["ER"], 0.1, 0.1, rng=8)
    assert a.shape != c.shape or not np.array_equal(a, c)


def test_run_many_reproducible_and_independent_of_n_jobs(nets):
    serial = run_many(nets["WS"], 0.1, 0.1, n_runs=16, base_seed=3, n_jobs=1)
    parallel = run_many(nets["WS"], 0.1, 0.1, n_runs=16, base_seed=3, n_jobs=2)
    assert len(serial) == len(parallel) == 16
    for a, b in zip(serial, parallel):
        np.testing.assert_array_equal(a, b)
    # distinct seeds per run -> runs are not all identical
    assert len({r.shape[0] for r in serial}) > 1


# --- additional checks ----------------------------------------------------


def test_infection_probability_formula():
    """A susceptible hub with m infected leaves is infected w.p. 1-(1-beta)^m."""
    m, beta, n_trials = 5, 0.1, 4000
    G = nx.star_graph(m)  # node 0 = centre, 1..m = leaves
    infected_after_one_step = 0
    for s in range(n_trials):
        _, states = run_sir(G, beta, gamma=0.0, rng=s, seeds=range(1, m + 1), t_max=1, record_states=True)
        infected_after_one_step += states[1, 0] == 1
    p_hat = infected_after_one_step / n_trials
    p = 1 - (1 - beta) ** m
    se = np.sqrt(p * (1 - p) / n_trials)
    assert abs(p_hat - p) < 4 * se


def test_recovery_is_geometric():
    """Isolated infected nodes recover after a Geometric(gamma) number of steps."""
    gamma, n = 0.2, 5000
    G = nx.empty_graph(n)
    frac = run_sir(G, 0.5, gamma, rng=1, seeds=np.arange(n), t_max=10_000)
    # I(t)/I(0) should equal (1 - gamma)^t
    t = np.arange(10)
    expected = (1 - gamma) ** t
    se = np.sqrt(expected * (1 - expected) / n)
    assert np.all(np.abs(frac[t, 1] - expected) < 4 * se + 1e-12)


def test_immune_never_infected_and_seeds_susceptible(nets):
    imm = np.arange(0, N_SMALL, 2)  # half the network vaccinated
    for seed in range(20):
        _, states = run_sir(nets["ER"], 0.5, 0.1, n_seed=5, rng=seed, immune=imm, record_states=True)
        assert np.all(states[:, imm] == 2)
        assert np.all(states[0, np.setdiff1d(np.arange(N_SMALL), imm)] != 2)
        assert (states[0] == 1).sum() == 5


def test_monotone_S_and_R(nets):
    frac = run_sir(nets["RGG"], 0.2, 0.1, rng=0)
    assert np.all(np.diff(frac[:, 0]) <= 1e-15)
    assert np.all(np.diff(frac[:, 2]) >= -1e-15)
    assert frac[-1, 1] == 0.0  # stopped because extinct


def test_transmissibility_roundtrip():
    for g in (0.05, 0.1, 0.5, 1.0):
        for b in (0.0, 0.01, 0.2, 0.9):
            assert beta_from_transmissibility(transmissibility(b, g), g) == pytest.approx(b)
    assert transmissibility(0.3, 1.0) == pytest.approx(0.3)


def test_pad_runs_holds_final_state():
    a = np.array([[0.9, 0.1, 0.0], [0.5, 0.0, 0.5]])
    b = np.array([[0.9, 0.1, 0.0], [0.8, 0.1, 0.1], [0.8, 0.0, 0.2]])
    out = pad_runs([a, b])
    assert out.shape == (2, 3, 3)
    np.testing.assert_array_equal(out[0, 2], a[-1])
