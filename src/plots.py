"""Publication figures. Every figure is saved to ``figures/`` as PNG (300 dpi)
and PDF.

Colour scheme (fixed across all figures; validated for colour-vision
deficiency with all-pairs CVD checks):

* compartments: S = blue, I = orange, R = aqua (all pairs CVD-safe);
* topologies: ER = violet, WS = ochre, BA = magenta, RGG = green. Four hues
  cannot all be CVD-separated, so every topology additionally has a fixed
  marker and line style (secondary encoding) and is labelled directly.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from src.config import FIGURES_DIR, TOPOLOGIES  # noqa: E402
from src.ode import solve_sir_ode  # noqa: E402

# --- consistent style ---------------------------------------------------------

STATE_COLORS: dict[str, str] = {"S": "#2a78d6", "I": "#eb6834", "R": "#1baf7a"}
STATE_ORDER: tuple[str, ...] = ("S", "I", "R")
TOPO_COLORS: dict[str, str] = {"ER": "#6250d6", "WS": "#c98500", "BA": "#d55181", "RGG": "#008300"}
TOPO_MARKERS: dict[str, str] = {"ER": "o", "WS": "s", "BA": "^", "RGG": "D"}
TOPO_LINESTYLES: dict[str, Any] = {"ER": "-", "WS": (0, (5, 1.5)), "BA": (0, (1.5, 1)), "RGG": (0, (5, 1.5, 1.5, 1.5))}
TOPO_LABELS: dict[str, str] = {
    "ER": "Erdős–Rényi", "WS": "Watts–Strogatz", "BA": "Barabási–Albert", "RGG": "Random geometric",
}
INK = "#0b0b0b"
INK_2 = "#52514e"
GRID = "#e4e3df"

STYLE: dict[str, Any] = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 8,
    "axes.titlesize": 8.5,
    "axes.labelsize": 8,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "legend.fontsize": 7,
    "axes.edgecolor": INK_2,
    "axes.labelcolor": INK,
    "xtick.color": INK_2,
    "ytick.color": INK_2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.6,
    "axes.grid": True,
    "grid.color": GRID,
    "grid.linewidth": 0.5,
    "lines.linewidth": 1.4,
    "legend.frameon": False,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "pdf.fonttype": 42,  # embed TrueType (editable text, journal-friendly)
    "ps.fonttype": 42,
}
plt.rcParams.update(STYLE)

FULL_WIDTH = 7.0  # inches, two-column journal page width
COL_WIDTH = 3.4


def save(fig: plt.Figure, name: str, outdir: Path = FIGURES_DIR) -> list[Path]:
    """Save ``fig`` as ``<name>.png`` (300 dpi) and ``<name>.pdf`` and close it.

    Returns:
        The two written paths.
    """
    outdir.mkdir(parents=True, exist_ok=True)
    paths = [outdir / f"{name}.png", outdir / f"{name}.pdf"]
    for p in paths:
        fig.savefig(p)
    plt.close(fig)
    return paths


def _panel_label(ax: plt.Axes, letter: str) -> None:
    ax.text(-0.02, 1.04, f"({letter})", transform=ax.transAxes, fontweight="bold", va="bottom", ha="right")


# --- figure 2: S/I/R curves vs ODE -------------------------------------------------


def plot_epidemic_curves(
    data: dict[str, Any], cfg: dict[str, Any], name: str = "fig2_sir_curves", outdir: Path = FIGURES_DIR
) -> list[Path]:
    """Figure 2: S/I/R trajectories per topology with the mean-field ODE.

    Solid line = pointwise median over **major outbreaks** (attack fraction
    above ``cfg["outbreak_threshold"]``); band = pointwise interquartile
    range; dashed line = homogeneous mean-field ODE with the network's
    measured <k> and i0 = n_seed / N. Panels share axes. The time axis is
    cropped at the 99th percentile of epidemic duration.

    Args:
        data: Output of :func:`src.experiments.epidemic_curves`.
        cfg: Configuration used to produce ``data``.
        name: Output file stem.
        outdir: Directory to save into.

    Returns:
        Paths of the saved PNG and PDF.
    """
    thr = cfg["outbreak_threshold"]
    i0 = cfg["n_seed"] / cfg["N"]
    curves = {}
    for topo in TOPOLOGIES:
        runs = data[f"{topo}_runs"]
        major = data[f"{topo}_attack"] > thr
        sel = runs[major] if major.any() else runs
        # crop where the upper quartile of prevalence has fallen below 0.2%
        q75_I = np.quantile(sel[:, :, 1], 0.75, axis=0)
        active = np.nonzero(q75_I > 0.002)[0]
        t_end = max(int(1.15 * (active[-1] + 1)) if active.size else 20, 20)
        curves[topo] = (sel, int(major.sum()), runs.shape[0], t_end)

    fig, axes = plt.subplots(1, 4, figsize=(FULL_WIDTH, 2.1), sharey=True)
    for ax, topo, letter in zip(axes, TOPOLOGIES, "abcd"):
        sel, n_major, n_runs, t_end = curves[topo]
        t = np.arange(t_end + 1)
        if sel.shape[1] < t_end + 1:  # hold final state (exact after extinction)
            sel = np.concatenate([sel, np.repeat(sel[:, -1:], t_end + 1 - sel.shape[1], axis=1)], axis=1)
        sel = sel[:, : t_end + 1]
        q25, q50, q75 = np.quantile(sel, [0.25, 0.5, 0.75], axis=0)
        ode = solve_sir_ode(cfg["beta"], cfg["gamma"], float(data[f"{topo}_mean_k"]), i0, t_end)
        for j, s in enumerate(STATE_ORDER):
            c = STATE_COLORS[s]
            ax.fill_between(t, q25[:, j], q75[:, j], color=c, alpha=0.22, lw=0)
            ax.plot(t, q50[:, j], color=c, lw=1.5, label=f"{s} (simulation median)")
            ax.plot(ode[:, 0], ode[:, j + 1], color=c, lw=1.0, ls=(0, (3, 2)), label=f"{s} (mean-field ODE)")
        ax.set_title(f"{TOPO_LABELS[topo]}", color=INK)
        ax.text(0.97, 0.5, f"major: {n_major}/{n_runs}", transform=ax.transAxes, ha="right", va="center",
                fontsize=6.5, color=INK_2)
        ax.set_xlim(0, t_end)
        ax.set_ylim(0, 1)
        ax.set_xlabel("time step")
        _panel_label(ax, letter)
    axes[0].set_ylabel("fraction of nodes")
    # direct labels on first panel (identity not by colour alone)
    sel0_runs, _, _, t0 = curves[TOPOLOGIES[0]]
    sel0 = np.median(sel0_runs[:, : t0 + 1], axis=0)
    t_peak0 = int(np.argmax(sel0[:, 1]))
    anchors = {  # (time index, text offset in points, horizontal alignment)
        "S": (int(np.argmax(sel0[:, 0] < 0.8)), (-4, 0), "right"),
        "I": (t_peak0, (4, 2), "left"),
        "R": (int(0.8 * t0), (0, -9), "center"),
    }
    for j, s in enumerate(STATE_ORDER):
        tj, off, ha = anchors[s]
        axes[0].annotate(s, (tj, sel0[tj, j]), xytext=off, textcoords="offset points", ha=ha, va="center",
                         color=INK, fontweight="bold", fontsize=7.5)

    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    handles = [Line2D([], [], color=STATE_COLORS[s], lw=1.5, label=s) for s in STATE_ORDER]
    handles += [
        Line2D([], [], color=INK_2, lw=1.5, label="median of major outbreaks"),
        Patch(color=INK_2, alpha=0.25, lw=0, label="interquartile range"),
        Line2D([], [], color=INK_2, lw=1.0, ls=(0, (3, 2)), label="mean-field ODE"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=6, bbox_to_anchor=(0.5, -0.1))
    fig.tight_layout(w_pad=0.6)
    return save(fig, name, outdir)


# --- shared helpers for figures 3-6 ---------------------------------------------


def _topology_handles() -> list[Any]:
    from matplotlib.lines import Line2D

    return [
        Line2D([], [], color=TOPO_COLORS[t], ls=TOPO_LINESTYLES[t], marker=TOPO_MARKERS[t], ms=4, lw=1.4,
               label=TOPO_LABELS[t])
        for t in TOPOLOGIES
    ]


def _grid(ax: plt.Axes) -> None:
    ax.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)


def _band(ax: plt.Axes, x: np.ndarray, lo: np.ndarray, hi: np.ndarray, color: str) -> None:
    ok = np.isfinite(lo) & np.isfinite(hi)
    if ok.any():
        ax.fill_between(x[ok], lo[ok], hi[ok], color=color, alpha=0.18, lw=0)


# --- figure 3: threshold sweep ----------------------------------------------------


def plot_threshold_sweep(
    data: dict[str, Any], cfg: dict[str, Any], name: str = "fig3_threshold_sweep", outdir: Path = FIGURES_DIR
) -> list[Path]:
    """Figure 3: outbreak probability, final size and peak prevalence vs. transmissibility T.

    Lines = estimates per topology (final size / peak averaged over major
    outbreaks); bands = 95% Wilson (probability) or bootstrap (means)
    intervals. Ticks under panel (a) mark each topology's message-passing
    threshold T_c = 1/lambda_NB.
    """
    df = data["summary"]
    fig, axes = plt.subplots(1, 3, figsize=(FULL_WIDTH, 2.3))
    panels = [("p_outbreak", "P(major outbreak)"), ("final_size", "final size | major"),
              ("peak", "peak prevalence | major")]
    for ax, (col, ylabel), letter in zip(axes, panels, "abc"):
        for ti, topo in enumerate(TOPOLOGIES):
            d = df[df["topology"] == topo]
            x = d["T"].to_numpy()
            c = TOPO_COLORS[topo]
            _band(ax, x, d[f"{col}_lo"].to_numpy(), d[f"{col}_hi"].to_numpy(), c)
            ax.plot(x, d[col], color=c, ls=TOPO_LINESTYLES[topo], marker=TOPO_MARKERS[topo], ms=3.5, lw=1.4,
                    markeredgecolor="white", markeredgewidth=0.5)
            if letter == "a":
                tc = float(data["Tc_SIR_NB"][ti])
                if np.isfinite(tc):
                    ax.plot([tc], [0.035], marker=TOPO_MARKERS[topo], color=c, ms=5, clip_on=False, zorder=5,
                            markeredgecolor="white", markeredgewidth=0.6, transform=ax.get_xaxis_transform())
        ax.set_xlim(0, 1)
        ax.set_ylim(bottom=0)
        if col != "peak":
            ax.set_ylim(0, 1.02)
        ax.set_xlabel("transmissibility T")
        ax.set_ylabel(ylabel)
        _grid(ax)
        _panel_label(ax, letter)
    axes[0].text(0.98, 0.04, "markers on baseline:\n$T_c = 1/\\lambda_{NB}$", transform=axes[0].transAxes,
                 ha="right", va="bottom", fontsize=6.5, color=INK_2)
    fig.legend(handles=_topology_handles(), loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.1))
    fig.tight_layout(w_pad=1.0)
    return save(fig, name, outdir)


# --- figure 4: phase diagram ---------------------------------------------------------


def plot_phase_diagram(
    data: dict[str, Any], cfg: dict[str, Any], name: str = "fig4_phase_diagram", outdir: Path = FIGURES_DIR
) -> list[Path]:
    """Figure 4: outbreak probability over mean degree k and transmissibility T.

    One heatmap per topology (single-hue sequential scale, 0 to 1). The line
    is the message-passing threshold T_c(k) = 1/lambda_NB of each network.
    """
    from matplotlib.colors import LinearSegmentedColormap

    cmap = LinearSegmentedColormap.from_list("seq_blue", ["#f4f3ee", "#a9c9f0", "#2a78d6", "#0d2f5e"])
    T, kv = data["T"], data["k_values"]
    major = data["attack"] > cfg["outbreak_threshold"]
    p = major.mean(axis=-1)  # (n_topo, n_k, n_beta)
    dT = T[1] - T[0] if T.size > 1 else 0.05
    T_edges = np.concatenate([T - dT / 2, [T[-1] + dT / 2]])
    k_edges = np.arange(kv.size + 1) - 0.5

    fig, axes = plt.subplots(1, 4, figsize=(FULL_WIDTH, 2.3), sharey=True)
    for ti, (ax, topo, letter) in enumerate(zip(axes, TOPOLOGIES, "abcd")):
        mesh = ax.pcolormesh(T_edges, k_edges, p[ti], cmap=cmap, vmin=0, vmax=1, shading="flat",
                             edgecolors="white", linewidth=0.3)
        tc = data["Tc_SIR_NB"][ti]
        ok = np.isfinite(tc) & (tc <= 1)
        if ok.any():
            ax.plot(tc[ok], np.arange(kv.size)[ok], color=INK, lw=1.2, marker="o", ms=3.5,
                    markeredgecolor="white", markeredgewidth=0.6)
        ax.set_title(TOPO_LABELS[topo], color=INK)
        ax.set_xlim(T_edges[0], T_edges[-1])
        ax.set_xlabel("transmissibility T")
        ax.set_yticks(np.arange(kv.size), [str(int(k)) for k in kv])
        _panel_label(ax, letter)
    axes[0].set_ylabel("mean degree k")
    cb = fig.colorbar(mesh, ax=axes, fraction=0.025, pad=0.02)
    cb.set_label("P(major outbreak)")
    cb.outline.set_visible(False)
    from matplotlib.lines import Line2D

    fig.legend(handles=[Line2D([], [], color=INK, lw=1.2, marker="o", ms=3.5,
                               label="message-passing threshold $T_c = 1/\\lambda_{NB}$")],
               loc="upper center", bbox_to_anchor=(0.45, -0.02))
    return save(fig, name, outdir)


# --- figure 5: clustering sweep --------------------------------------------------------


def plot_clustering_sweep(
    data: dict[str, Any], cfg: dict[str, Any], name: str = "fig5_clustering_sweep", outdir: Path = FIGURES_DIR
) -> list[Path]:
    """Figure 5: Watts-Strogatz rewiring p - structure and epidemic outcomes.

    (a) normalised clustering C(p)/C(0) and path length L(p)/L(0);
    (b) outbreak probability and final size; (c) peak prevalence; (d) time to
    peak (means over major outbreaks with 95% intervals). The epidemic uses
    the default (beta, gamma).
    """
    df = data["summary"]
    p = df["p"].to_numpy()
    fig, axes = plt.subplots(1, 4, figsize=(FULL_WIDTH, 2.1))

    def line(ax, y, lo=None, hi=None, color=INK, marker="o", ls="-", label=None):
        if lo is not None:
            _band(ax, p, lo, hi, color)
        ax.plot(p, y, color=color, marker=marker, ls=ls, ms=3.5, lw=1.4, markeredgecolor="white",
                markeredgewidth=0.5, label=label)

    ax = axes[0]
    line(ax, df["C_over_C0"], color=TOPO_COLORS["WS"], marker="s", label="C(p)/C(0)")
    line(ax, df["L_over_L0"], color=INK_2, marker="o", ls=(0, (3, 1.5)), label="L(p)/L(0)")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("relative to ring lattice")
    ax.legend(loc="lower left")

    ax = axes[1]
    line(ax, df["p_outbreak"], df["p_outbreak_lo"], df["p_outbreak_hi"], color=INK, marker="o",
         label="P(major outbreak)")
    line(ax, df["final_size"], df["final_size_lo"], df["final_size_hi"], color=TOPO_COLORS["WS"], marker="s",
         ls=(0, (3, 1.5)), label="final size | major")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("fraction")
    ax.legend(loc="lower right")

    ax = axes[2]
    line(ax, df["peak"], df["peak_lo"], df["peak_hi"], color=STATE_COLORS["I"])
    ax.set_ylim(bottom=0)
    ax.set_ylabel("peak prevalence | major")

    ax = axes[3]
    line(ax, df["t_peak"], df["t_peak_lo"], df["t_peak_hi"], color=STATE_COLORS["I"])
    ax.set_ylim(bottom=0)
    ax.set_ylabel("time to peak | major (steps)")

    for ax, letter in zip(axes, "abcd"):
        ax.set_xscale("log")
        ax.set_xlabel("rewiring probability p")
        _grid(ax)
        _panel_label(ax, letter)
    fig.tight_layout(w_pad=0.8)
    return save(fig, name, outdir)


# --- figure 6: interventions ----------------------------------------------------------

STRATEGY_STYLE: dict[str, dict[str, Any]] = {
    "random": {"color": INK_2, "marker": "o", "ls": (0, (3, 1.5)), "label": "random"},
    "degree": {"color": "#e34948", "marker": "^", "ls": "-", "label": "highest degree"},
    "acquaintance": {"color": "#2a78d6", "marker": "s", "ls": (0, (5, 1.5, 1.5, 1.5)), "label": "acquaintance"},
}


def plot_interventions(
    data: dict[str, Any], cfg: dict[str, Any], name: str = "fig6_interventions", outdir: Path = FIGURES_DIR
) -> list[Path]:
    """Figure 6: expected attack fraction vs. vaccination coverage, per topology.

    y = mean attack fraction over *all* runs (immunised nodes excluded), i.e.
    the expected burden including the chance of no outbreak; bands = 95%
    bootstrap interval of that mean. The dotted line is the homogeneous
    mean-field final size under random vaccination.
    """
    from matplotlib.lines import Line2D

    from src.ode import basic_reproduction_number, final_size

    cov = data["coverage"]
    rng = np.random.default_rng(cfg["seed"])
    strategies = list(STRATEGY_STYLE)
    fig, axes = plt.subplots(1, 4, figsize=(FULL_WIDTH, 2.2), sharey=True)
    for ti, (ax, topo, letter) in enumerate(zip(axes, TOPOLOGIES, "abcd")):
        for si, strat in enumerate(strategies):
            st = STRATEGY_STYLE[strat]
            att = data["attack"][ti, si]  # (n_cov, n_runs)
            ci = np.array([_mean_ci(a, rng, cfg) for a in att])
            _band(ax, cov, ci[:, 0], ci[:, 1], st["color"])
            ax.plot(cov, att.mean(axis=1), color=st["color"], marker=st["marker"], ls=st["ls"], ms=3.5, lw=1.4,
                    markeredgecolor="white", markeredgewidth=0.5)
        R0 = basic_reproduction_number(cfg["beta"], cfg["gamma"], float(data["mean_k"][ti]))
        cc = np.linspace(cov.min(), cov.max(), 100)
        ax.plot(cc, [final_size(R0, r0=c) for c in cc], color=INK, lw=0.9, ls=(0, (1, 1.5)))
        ax.set_title(TOPO_LABELS[topo], color=INK)
        ax.set_xlabel("vaccination coverage")
        ax.set_ylim(0, 1)
        _grid(ax)
        _panel_label(ax, letter)
    axes[0].set_ylabel("expected attack fraction")
    handles = [Line2D([], [], color=s["color"], marker=s["marker"], ls=s["ls"], ms=4, lw=1.4, label=s["label"])
               for s in STRATEGY_STYLE.values()]
    handles.append(Line2D([], [], color=INK, lw=0.9, ls=(0, (1, 1.5)), label="mean-field ODE (random)"))
    fig.legend(handles=handles, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.1))
    fig.tight_layout(w_pad=0.6)
    return save(fig, name, outdir)


def _mean_ci(x: np.ndarray, rng: np.random.Generator, cfg: dict[str, Any]) -> tuple[float, float]:
    from src.experiments import bootstrap_ci

    return bootstrap_ci(x, rng, cfg["n_bootstrap"], cfg["ci_level"])


# --- figure 1: network panel --------------------------------------------------------


def _layout(G: Any, topo: str, seed: int) -> dict[int, tuple[float, float]]:
    """Drawing positions: ring for WS, true coordinates for RGG, spring layout otherwise."""
    import networkx as nx

    if topo == "WS":
        return nx.circular_layout(G)
    if topo == "RGG":
        return {i: G.nodes[i]["pos"] for i in G.nodes}
    return nx.spring_layout(G, seed=seed, k=1.5 / np.sqrt(G.number_of_nodes()), iterations=200)


def _draw_edges(ax: plt.Axes, pos: np.ndarray, edges: np.ndarray, periodic: bool = False, **kw: Any) -> None:
    """Draw edges as one LineCollection; on a torus, edges that wrap around are omitted."""
    from matplotlib.collections import LineCollection

    seg = pos[edges]  # (m, 2, 2)
    if periodic:
        seg = seg[np.all(np.abs(seg[:, 0] - seg[:, 1]) < 0.5, axis=1)]
    ax.add_collection(LineCollection(seg, **kw))


def plot_networks(
    data: dict[str, Any] | None, cfg: dict[str, Any], name: str = "fig1_networks", outdir: Path = FIGURES_DIR
) -> list[Path]:
    """Figure 1: the four topologies - sample drawings and degree distributions.

    Top row: one realisation of each topology with ``cfg["n_vis"]`` nodes and
    mean degree ``cfg["k"]`` (node area proportional to degree; RGG drawn at
    its true positions, wrap-around edges of the torus omitted). Bottom row:
    degree distribution P(k) of the full-size networks used in the
    experiments (``cfg["N"]`` nodes): bars on linear axes for ER / WS / RGG
    with the Poisson(<k>) reference, and log-log points for BA with the
    k^-3 reference slope of preferential attachment.

    ``data`` is unused (the networks are rebuilt deterministically from the seed).
    """
    from scipy.stats import poisson

    from src.experiments import build_networks

    small = build_networks(cfg, N=cfg["n_vis"])
    full = build_networks(cfg)
    fig, axes = plt.subplots(2, 4, figsize=(FULL_WIDTH, 3.9), gridspec_kw={"height_ratios": [1.25, 1]})
    for col, topo in enumerate(TOPOLOGIES):
        c = TOPO_COLORS[topo]
        # --- drawing ---
        ax = axes[0, col]
        G = small[topo]
        lay = _layout(G, topo, cfg["seed"])
        pos = np.array([lay[i] for i in range(G.number_of_nodes())])
        deg = np.array([d for _, d in sorted(G.degree())])
        _draw_edges(ax, pos, np.array(G.edges()), periodic=(topo == "RGG" and cfg["rgg_periodic"]),
                    colors=GRID, linewidths=0.4, zorder=1)
        ax.scatter(pos[:, 0], pos[:, 1], s=2 + 1.2 * deg, color=c, edgecolors="white", linewidths=0.3, zorder=2)
        ax.set_title(TOPO_LABELS[topo], color=INK)
        # adjust the data limits, not the axes box, so all four boxes (and their
        # titles / panel labels) stay the same size and aligned across the row
        ax.set_aspect("equal", adjustable="datalim")
        ax.axis("off")
        _panel_label(ax, "abcd"[col])
        # --- degree distribution ---
        ax = axes[1, col]
        dfull = np.array([d for _, d in full[topo].degree()])
        kmean = dfull.mean()
        ks, counts = np.unique(dfull, return_counts=True)
        pk = counts / dfull.size
        if topo == "BA":
            # logarithmic binning: P(k) = (count in bin) / (N * bin width), plotted at the
            # geometric bin centre, so the sparse heavy tail is not a cloud of single counts
            edges = np.unique(np.round(np.geomspace(ks.min(), ks.max() + 1, 12)).astype(int))
            cnt, _ = np.histogram(dfull, bins=edges)
            dens = cnt / (dfull.size * np.diff(edges))
            ctr = np.sqrt(edges[:-1] * (edges[1:] - 1).clip(min=edges[:-1]))
            ok = cnt > 0
            ax.loglog(ctr[ok], dens[ok], ls="none", marker=TOPO_MARKERS[topo], ms=4, color=c,
                      markeredgecolor="white", markeredgewidth=0.4)
            kk = np.array([ctr[ok][0], ctr[ok][-1]])
            ax.loglog(kk, dens[ok][0] * (kk / kk[0]) ** -3.0, color=INK_2, lw=0.9, ls=(0, (3, 2)))
            ax.text(0.05, 0.06, "dashed: slope $-3$", transform=ax.transAxes, ha="left", va="bottom", fontsize=6,
                    color=INK_2)
            from matplotlib.ticker import LogLocator, NullFormatter, ScalarFormatter

            ax.xaxis.set_major_locator(LogLocator(base=10, subs=(1.0, 3.0)))
            ax.xaxis.set_major_formatter(ScalarFormatter())
            ax.xaxis.set_minor_formatter(NullFormatter())
        else:
            ax.bar(ks, pk, width=0.8, color=c, linewidth=0)
            kk = np.arange(0, ks.max() + 3)
            ref = poisson.pmf(kk, kmean)
            ax.plot(kk, ref, color=INK_2, lw=0.9, ls=(0, (3, 2)), marker="o", ms=1.8)
            ax.set_xlim(-0.8, ks.max() + 2.5)
            ax.set_ylim(0, 1.3 * max(pk.max(), ref.max()))  # headroom for the annotations
            if col == 0:
                ax.text(0.03, 0.97, "dashed:\nPoisson($\\langle k\\rangle$)", transform=ax.transAxes, ha="left",
                        va="top", fontsize=6, color=INK_2)
        ax.set_xlabel("degree k" + (" (log)" if topo == "BA" else ""))
        ax.text(0.97, 0.97, f"$\\langle k\\rangle$ = {kmean:.2f}", transform=ax.transAxes,
                ha="right", va="top", fontsize=6.5, color=INK)
        _grid(ax)
        _panel_label(ax, "efgh"[col])
    axes[1, 0].set_ylabel("P(k)")
    fig.tight_layout(h_pad=0.8, w_pad=0.8)
    return save(fig, name, outdir)


# --- figure 7: spatial propagation snapshots ------------------------------------------------


def _snapshot_times(frac: np.ndarray, n: int = 4) -> list[int]:
    """t = 0, half-way to the peak, the peak of I(t), and when I has fallen to
    a quarter of its peak after the peak (or the end of the run)."""
    I = frac[:, 1]
    t_peak = int(np.argmax(I))
    after = np.nonzero(I[t_peak:] <= I[t_peak] / 4)[0]
    t_late = t_peak + int(after[0]) if after.size else frac.shape[0] - 1
    times = [0, max(1, t_peak // 2), t_peak, t_late]
    return times[:n]


def _state_colors(state: np.ndarray) -> np.ndarray:
    from matplotlib.colors import to_rgba

    lut = np.array([to_rgba(STATE_COLORS[s]) for s in STATE_ORDER])
    return lut[state]


def plot_spread_snapshots(
    data: dict[str, Any], cfg: dict[str, Any], name: str = "fig7_spread_snapshots", outdir: Path = FIGURES_DIR
) -> list[Path]:
    """Figure 7: S/I/R state of every node of a small RGG at four time points.

    Positions are the nodes' true coordinates (fixed across panels); the seed
    node is ringed. Data from :func:`src.experiments.spread_vis`.
    """
    from matplotlib.lines import Line2D

    pos, edges, states, frac = data["pos"], data["edges"], data["states"], data["frac"]
    seed = int(data["seed_node"])
    times = _snapshot_times(frac)
    fig, axes = plt.subplots(1, 4, figsize=(FULL_WIDTH, 2.2))
    for ax, t, letter in zip(axes, times, "abcd"):
        _draw_edges(ax, pos, edges, periodic=cfg["rgg_periodic"], colors=GRID, linewidths=0.4, zorder=1)
        ax.scatter(pos[:, 0], pos[:, 1], s=12, c=_state_colors(states[t]), edgecolors="white", linewidths=0.4,
                   zorder=2)
        ax.scatter([pos[seed, 0]], [pos[seed, 1]], s=55, facecolors="none", edgecolors=INK, linewidths=0.9, zorder=3)
        s, i, r = frac[t]
        ax.set_title(f"t = {t}", color=INK)
        ax.text(0.5, -0.04, f"S {s:.0%}   I {i:.0%}   R {r:.0%}", transform=ax.transAxes, ha="center", va="top",
                fontsize=6.5, color=INK_2)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_color(GRID)
        _panel_label(ax, letter)
    handles = [Line2D([], [], ls="none", marker="o", ms=5, color=STATE_COLORS[s], label=lab)
               for s, lab in zip(STATE_ORDER, ("susceptible", "infected", "recovered"))]
    handles.append(Line2D([], [], ls="none", marker="o", ms=7, markerfacecolor="none", markeredgecolor=INK,
                          label="seed node"))
    fig.legend(handles=handles, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.1))
    fig.tight_layout(w_pad=0.5)
    return save(fig, name, outdir)


# --- animated GIF of the same run -----------------------------------------------------------


def make_spread_gif(
    data: dict[str, Any], cfg: dict[str, Any], name: str = "spread_rgg", outdir: Path = FIGURES_DIR,
    max_frames: int = 120, frame_ms: int = 90,
) -> list[Path]:
    """Animated GIF: node states on the RGG (left) and S/I/R fractions with a
    moving time cursor (right), for the run of :func:`src.experiments.spread_vis`.

    At most ``max_frames`` evenly spaced time steps are rendered; the last
    frame is held for 1.5 s.
    """
    from PIL import Image

    pos, edges, states, frac = data["pos"], data["edges"], data["states"], data["frac"]
    seed = int(data["seed_node"])
    T = states.shape[0]
    frames_t = np.unique(np.linspace(0, T - 1, min(T, max_frames)).astype(int))

    fig, (ax, axc) = plt.subplots(1, 2, figsize=(6.4, 3.2), dpi=100, gridspec_kw={"width_ratios": [1, 1.15]})
    _draw_edges(ax, pos, edges, periodic=cfg["rgg_periodic"], colors=GRID, linewidths=0.5, zorder=1)
    sc = ax.scatter(pos[:, 0], pos[:, 1], s=22, c=_state_colors(states[0]), edgecolors="white", linewidths=0.5,
                    zorder=2)
    ax.scatter([pos[seed, 0]], [pos[seed, 1]], s=90, facecolors="none", edgecolors=INK, linewidths=1.0, zorder=3)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect("equal")
    ax.axis("off")
    title = ax.set_title("", color=INK, fontsize=9)
    t = np.arange(T)
    for j, s in enumerate(STATE_ORDER):
        axc.plot(t, frac[:, j], color=STATE_COLORS[s], lw=1.6)
        axc.text(T - 1, frac[-1, j], f" {s}", color=INK, fontsize=8, fontweight="bold", va="center", ha="left")
    cursor = axc.axvline(0, color=INK_2, lw=0.8)
    axc.set_xlim(0, T - 1)
    axc.set_ylim(0, 1)
    axc.set_xlabel("time step")
    axc.set_ylabel("fraction of nodes")
    _grid(axc)
    fig.suptitle(f"SIR spread on a random geometric graph (N = {pos.shape[0]})", fontsize=9, color=INK)
    fig.tight_layout()

    images = []
    for ti in frames_t:
        sc.set_facecolors(_state_colors(states[ti]))
        cursor.set_xdata([ti, ti])
        title.set_text(f"t = {ti}")
        fig.canvas.draw()
        rgba = np.asarray(fig.canvas.buffer_rgba())
        images.append(Image.fromarray(rgba[..., :3].copy()).quantize(colors=64, method=Image.Quantize.MEDIANCUT))
    plt.close(fig)

    outdir.mkdir(parents=True, exist_ok=True)
    path = outdir / f"{name}.gif"
    durations = [frame_ms] * (len(images) - 1) + [1500]
    images[0].save(path, save_all=True, append_images=images[1:], duration=durations, loop=0, optimize=True)
    return [path]


# --- interactive PyVis page -------------------------------------------------------------------


def make_pyvis_html(
    data: dict[str, Any], cfg: dict[str, Any], name: str = "network_rgg_spread", outdir: Path = FIGURES_DIR
) -> list[Path]:
    """Interactive PyVis page of the RGG run of :func:`src.experiments.spread_vis`.

    Nodes sit at their true coordinates (physics off, so the spatial layout
    is preserved). Infected nodes are coloured by the step at which they were
    infected (light = early, dark = late, single-hue sequential scale);
    nodes never infected are drawn in the susceptible blue. Hovering a node
    shows its degree and its infection / recovery times. Wrap-around edges
    of the torus are hidden. The page is self-contained (vis.js inlined).
    """
    from matplotlib.colors import LinearSegmentedColormap, to_hex
    from pyvis.network import Network

    pos, edges, states = data["pos"], data["edges"], data["states"]
    seed = int(data["seed_node"])
    n = pos.shape[0]
    deg = np.bincount(edges.ravel(), minlength=n)

    def first(cond: np.ndarray) -> np.ndarray:
        """First time index at which ``cond`` holds per node (-1 if never)."""
        hit = cond.any(axis=0)
        return np.where(hit, cond.argmax(axis=0), -1)

    t_inf = first(states == 1)
    t_rec = first(states == 2)
    t_max_inf = max(int(t_inf.max()), 1)
    cmap = LinearSegmentedColormap.from_list("inf_time", ["#f9c9a8", "#eb6834", "#7a2a08"])

    net = Network(height="760px", width="100%", bgcolor="#fcfcfb", font_color=INK, cdn_resources="in_line",
                  heading="")
    net.toggle_physics(False)
    scale = 720
    for i in range(n):
        if t_inf[i] >= 0:
            color = to_hex(cmap(t_inf[i] / t_max_inf))
            info = f"infected at t = {t_inf[i]}" + (f", recovered at t = {t_rec[i]}" if t_rec[i] >= 0 else "")
        else:
            color = STATE_COLORS["S"]
            info = "never infected"
        label = "seed" if i == seed else " "
        net.add_node(
            int(i), label=label, title=f"node {i} | degree {deg[i]} | {info}", color=color,
            x=float(pos[i, 0] * scale), y=float((1 - pos[i, 1]) * scale), size=6 + 1.5 * float(deg[i]) ** 0.5 * 2,
            borderWidth=3 if i == seed else 1, shape="dot",
        )
    for a, b in edges:
        wrap = bool(np.any(np.abs(pos[a] - pos[b]) >= 0.5)) and cfg["rgg_periodic"]
        net.add_edge(int(a), int(b), color=GRID, width=0.8, hidden=wrap)

    import re

    html = net.generate_html(notebook=False)
    # vis.js is inlined; pyvis's template still links Bootstrap from a CDN (only used for its
    # optional select/filter menus, which are off) - drop it so the page works offline.
    html = re.sub(r"<(?:script|link)[^>]*bootstrap[^>]*>(?:\s*</script>)?", "", html)
    legend = (
        "<div style=\"font-family:Arial,sans-serif;font-size:14px;color:#0b0b0b;padding:8px 12px;\">"
        f"<b>SIR spread on a random geometric graph</b> (N = {n}, &lt;k&gt; = {2 * len(edges) / n:.2f}, "
        f"&beta; = {cfg['beta']}, &gamma; = {cfg['gamma']}). Node colour = time of infection "
        "(<span style=\"color:#d9895a\">light: early</span> &rarr; <span style=\"color:#7a2a08\">dark: late</span>); "
        f"<span style=\"color:{STATE_COLORS['S']}\">blue</span> = never infected. "
        "Hover a node for details; scroll to zoom.</div>"
    )
    html = html.replace("<body>", "<body>\n" + legend, 1)
    outdir.mkdir(parents=True, exist_ok=True)
    path = outdir / f"{name}.html"
    path.write_text(html, encoding="utf-8")
    return [path]
