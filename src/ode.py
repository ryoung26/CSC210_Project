"""Mean-field (ODE) SIR model and theoretical epidemic thresholds.

Homogeneous mean-field model
----------------------------
For fractions s, i, r (s + i + r = 1)::

    ds/dt = -beta_eff * s * i
    di/dt =  beta_eff * s * i - gamma_rate * i
    dr/dt =  gamma_rate * i

integrated with :func:`scipy.integrate.solve_ivp`, one time unit = one
simulation step.

Mapping from the discrete-time simulation (``src/simulate.py``)
--------------------------------------------------------------
The simulation uses per-step *probabilities* beta (per infected neighbour) and
gamma. They are converted to continuous-time *rates* by matching the per-step
escape probabilities::

    beta_rate  = -ln(1 - beta)     so  exp(-beta_rate)  = 1 - beta
    gamma_rate = -ln(1 - gamma)    so  exp(-gamma_rate) = 1 - gamma

With these rates a susceptible node with m infected neighbours escapes
infection during one unit of time with probability exp(-beta_rate m) =
(1 - beta)^m, exactly the simulation rule, and an infected node remains
infected for t steps with probability exp(-gamma_rate t) = (1 - gamma)^t.
Each node has on average <k> neighbours, giving the force of infection
``beta_eff = beta_rate * <k>`` and basic reproduction number
``R0 = beta_eff / gamma_rate``.

Known discretisation difference: in the synchronous simulation an infected
node makes transmission attempts in every step it is infectious, on average
1/gamma steps, whereas the ODE infectious period has mean 1/gamma_rate. Hence
the simulation's effective R0 is larger than the ODE's by the factor
gamma_rate / gamma (1.054 for gamma = 0.1); this is O(gamma) and vanishes as
gamma -> 0.

Thresholds
----------
Mean-field thresholds are critical values of the rate ratio
lambda = beta_rate / gamma_rate:

* homogeneous mean field:         lambda_c = 1 / <k>
* heterogeneous mean field (HMF): lambda_c = <k> / <k^2>   (Pastor-Satorras & Vespignani 2001)
* quenched mean field (QMF):      lambda_c = 1 / Lambda_max (Wang et al. 2003; Chakrabarti et al. 2008)

These are derived for SIS dynamics / the linearised mean-field ODE. For SIR
on a network the exact mapping is to bond percolation with occupation
probability equal to the per-edge transmissibility T (see
:func:`src.simulate.transmissibility`), giving critical values of T:

* HMF SIR / configuration-model percolation: T_c = <k> / (<k^2> - <k>)
  (Newman 2002; Moreno, Pastor-Satorras & Vespignani 2002)
* message passing / non-backtracking:       T_c = 1 / lambda_NB
  (Karrer, Newman & Zdeborova 2014)

:func:`thresholds` expresses all of them as a critical per-step beta and the
corresponding T at a given gamma so they can be drawn on one axis.
"""

from __future__ import annotations

import networkx as nx
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

from src.networks import degree_moments, largest_adjacency_eigenvalue, largest_nonbacktracking_eigenvalue
from src.simulate import beta_from_transmissibility, transmissibility


# --- parameter mapping ----------------------------------------------------


def prob_to_rate(p: float | np.ndarray) -> float | np.ndarray:
    """Convert a per-step probability to a rate: ``-ln(1 - p)``."""
    return -np.log1p(-np.asarray(p, dtype=float)) if np.ndim(p) else -np.log1p(-float(p))


def rate_to_prob(rate: float | np.ndarray) -> float | np.ndarray:
    """Inverse of :func:`prob_to_rate`: ``1 - exp(-rate)``."""
    return -np.expm1(-np.asarray(rate, dtype=float)) if np.ndim(rate) else -np.expm1(-float(rate))


def ode_rates(beta: float, gamma: float, mean_k: float) -> tuple[float, float]:
    """Return ``(beta_eff, gamma_rate)`` for the mean-field ODE.

    Args:
        beta: Per-contact, per-step transmission probability of the simulation.
        gamma: Per-step recovery probability of the simulation.
        mean_k: Mean degree <k> of the network.

    Returns:
        ``beta_eff = -ln(1 - beta) * <k>`` and ``gamma_rate = -ln(1 - gamma)``.
    """
    return prob_to_rate(beta) * mean_k, prob_to_rate(gamma)


def basic_reproduction_number(beta: float, gamma: float, mean_k: float) -> float:
    """Mean-field R0 = beta_eff / gamma_rate (see :func:`ode_rates`)."""
    b, g = ode_rates(beta, gamma, mean_k)
    return b / g


# --- ODE --------------------------------------------------------------------


def solve_sir_ode(
    beta: float,
    gamma: float,
    mean_k: float,
    i0: float,
    t_max: float,
    r0: float = 0.0,
    t_eval: np.ndarray | None = None,
) -> np.ndarray:
    """Integrate the homogeneous mean-field SIR ODE on population fractions.

    Args:
        beta: Per-step transmission probability (converted via :func:`ode_rates`).
        gamma: Per-step recovery probability.
        mean_k: Mean degree <k>.
        i0: Initial infected fraction (e.g. n_seed / N).
        t_max: End time (in simulation steps).
        r0: Initial removed fraction (e.g. vaccination coverage).
        t_eval: Output times; default is every integer step 0..t_max.

    Returns:
        Array of shape (len(t_eval), 4) with columns t, s, i, r.
    """
    beta_eff, gamma_rate = ode_rates(beta, gamma, mean_k)
    if t_eval is None:
        t_eval = np.arange(0, int(t_max) + 1, dtype=float)

    def rhs(_t: float, y: np.ndarray) -> list[float]:
        s, i, _ = y
        inc = beta_eff * s * i
        return [-inc, inc - gamma_rate * i, gamma_rate * i]

    y0 = [1.0 - i0 - r0, i0, r0]
    sol = solve_ivp(rhs, (0.0, float(t_eval[-1])), y0, t_eval=t_eval, method="LSODA", rtol=1e-9, atol=1e-12)
    if not sol.success:
        raise RuntimeError(f"ODE integration failed: {sol.message}")
    return np.column_stack([sol.t, sol.y.T])


def final_size(R0: float, i0: float = 0.0, r0: float = 0.0) -> float:
    """Final attack fraction of the mean-field SIR model.

    Solves the final-size relation ``s_inf = s0 exp(-R0 (s0 + i0 - s_inf))``
    with ``s0 = 1 - i0 - r0`` and returns ``1 - s_inf - r0``, the fraction of
    the population that was infected (initially infected included).
    With ``i0 = 0`` the limit i0 -> 0+ is returned: 0 if R0 s0 <= 1, otherwise
    the non-trivial root.
    """
    s0 = 1.0 - i0 - r0

    def f(s: float) -> float:
        return s - s0 * np.exp(-R0 * (s0 + i0 - s))

    if i0 == 0.0:
        if R0 * s0 <= 1.0:
            return 0.0
        # s = s0 is a trivial root; f > 0 just below it, so bracket the other root.
        hi = s0 * (1.0 - 1e-12)
    else:
        hi = s0  # f(s0) > 0 when i0 > 0
    s_inf = brentq(f, 1e-300, hi, xtol=1e-15)
    return 1.0 - s_inf - r0


# --- thresholds ----------------------------------------------------------


def homogeneous_threshold(mean_k: float) -> float:
    """Homogeneous mean-field threshold (beta_rate/gamma_rate)_c = 1/<k>."""
    return 1.0 / mean_k


def hmf_threshold(mean_k: float, mean_k2: float) -> float:
    """Heterogeneous mean-field threshold (beta_rate/gamma_rate)_c = <k>/<k^2> (SIS form)."""
    return mean_k / mean_k2


def qmf_threshold(lambda_max: float) -> float:
    """Quenched mean-field threshold (beta_rate/gamma_rate)_c = 1/Lambda_max (SIS form)."""
    return 1.0 / lambda_max


def sir_percolation_threshold(mean_k: float, mean_k2: float) -> float:
    """SIR transmissibility threshold T_c = <k>/(<k^2> - <k>) (configuration-model bond percolation)."""
    return mean_k / (mean_k2 - mean_k)


def nonbacktracking_threshold(lambda_nb: float) -> float:
    """SIR transmissibility threshold T_c = 1/lambda_NB (message passing)."""
    return 1.0 / lambda_nb


def ratio_to_beta(lambda_c: float, gamma: float) -> float:
    """Per-step beta whose rate ratio beta_rate / gamma_rate equals ``lambda_c``."""
    return float(rate_to_prob(lambda_c * prob_to_rate(gamma)))


def thresholds(G: nx.Graph, gamma: float) -> dict[str, dict[str, float]]:
    """All theoretical thresholds of a network, expressed on common axes.

    Mean-field thresholds (critical rate ratios) are converted to a critical
    per-step beta via :func:`ratio_to_beta`; SIR transmissibility thresholds
    via :func:`src.simulate.beta_from_transmissibility`. Every entry then also
    reports the corresponding T and the probability ratio beta/gamma.

    Args:
        G: Contact network.
        gamma: Per-step recovery probability used in the experiments.

    Returns:
        ``{name: {"kind", "native", "beta_c", "T_c", "beta_over_gamma_c"}}`` for
        names ``"homogeneous"``, ``"HMF"``, ``"QMF"`` (``kind="rate_ratio"``)
        and ``"SIR_HMF"``, ``"SIR_NB"`` (``kind="transmissibility"``).
        A threshold that would require beta > 1 is reported as NaN.
    """
    k1, k2 = degree_moments(G)
    lam = largest_adjacency_eigenvalue(G)
    lam_nb = largest_nonbacktracking_eigenvalue(G)
    raw = {
        "homogeneous": ("rate_ratio", homogeneous_threshold(k1)),
        "HMF": ("rate_ratio", hmf_threshold(k1, k2)),
        "QMF": ("rate_ratio", qmf_threshold(lam)),
        "SIR_HMF": ("transmissibility", sir_percolation_threshold(k1, k2)),
        "SIR_NB": ("transmissibility", nonbacktracking_threshold(lam_nb) if lam_nb > 0 else np.inf),
    }
    out: dict[str, dict[str, float]] = {}
    for name, (kind, value) in raw.items():
        if kind == "rate_ratio":
            beta_c = ratio_to_beta(value, gamma)
        else:
            beta_c = float(beta_from_transmissibility(value, gamma)) if value <= 1 else np.nan
        valid = np.isfinite(beta_c) and 0 <= beta_c <= 1
        out[name] = {
            "kind": kind,
            "native": float(value),
            "beta_c": beta_c if valid else np.nan,
            "T_c": transmissibility(beta_c, gamma) if valid else np.nan,
            "beta_over_gamma_c": beta_c / gamma if valid else np.nan,
        }
    return out
