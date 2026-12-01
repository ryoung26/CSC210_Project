"""Construction and characterisation of the contact networks.

Four topologies are generated with (approximately) matched mean degree ``k``:

* **ER**  - Erdos-Renyi G(N, p) with p = k / (N - 1); E[<k>] = k exactly.
* **WS**  - Watts-Strogatz small world, ring lattice of degree k with rewiring
  probability p; <k> = k exactly (k must be even).
* **BA**  - Barabasi-Albert preferential attachment with m = k / 2 edges per new
  node; <k> = 2m - m(m+1)/N -> k for large N (k must be even).
* **RGG** - Random geometric graph: N points uniform in the unit square,
  connected if their distance is below r = sqrt(k / (pi N)). With
  ``periodic=True`` (default) distances are measured on the unit torus, so
  every node has expected degree (N - 1) pi r^2 ~ k with no boundary deficit.
  Node positions are stored in the node attribute ``"pos"``.

Randomness: a single integer ``seed`` is expanded with
:class:`numpy.random.SeedSequence` into independent child seeds, one per
topology, so each graph is reproducible and independent of the others.
"""

from __future__ import annotations

from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.spatial import cKDTree

TOPOLOGY_ORDER: tuple[str, ...] = ("ER", "WS", "BA", "RGG")


def _child_seeds(seed: int, n: int) -> list[int]:
    """Derive ``n`` independent integer seeds from one master seed."""
    children = np.random.SeedSequence(seed).spawn(n)
    return [int(c.generate_state(1, dtype=np.uint32)[0]) for c in children]


def random_geometric_graph(
    N: int, radius: float, seed: int, periodic: bool = True
) -> nx.Graph:
    """Random geometric graph in the unit square, optionally periodic.

    Args:
        N: Number of nodes.
        radius: Connection radius; nodes i, j are linked iff ``d(i, j) < radius``.
        seed: Seed for :func:`numpy.random.default_rng` (node positions).
        periodic: If True use the minimum-image (torus) distance, removing the
            reduced degree of nodes near the boundary.

    Returns:
        Undirected graph with nodes ``0..N-1``; node attribute ``"pos"`` holds
        the (x, y) coordinate as a tuple of floats.
    """
    rng = np.random.default_rng(seed)
    pos = rng.random((N, 2))
    # KD-tree with boxsize implements periodic boundary conditions exactly.
    tree = cKDTree(pos, boxsize=1.0 if periodic else None)
    pairs = tree.query_pairs(r=radius, output_type="ndarray")
    G = nx.Graph()
    G.add_nodes_from(range(N))
    G.add_edges_from(map(tuple, pairs))
    nx.set_node_attributes(G, {i: (float(x), float(y)) for i, (x, y) in enumerate(pos)}, "pos")
    G.graph.update(radius=radius, periodic=periodic)
    return G


def make_network(
    name: str, N: int, k: int, seed: int, ws_p: float = 0.1, rgg_periodic: bool = True
) -> nx.Graph:
    """Build one network of the given topology with target mean degree ``k``.

    Args:
        name: One of ``"ER"``, ``"WS"``, ``"BA"``, ``"RGG"``.
        N: Number of nodes.
        k: Target mean degree. Must be even for ``"WS"`` and ``"BA"``.
        seed: Integer seed for this graph.
        ws_p: Rewiring probability for Watts-Strogatz.
        rgg_periodic: Use torus distances for the random geometric graph.

    Returns:
        The generated :class:`networkx.Graph` with nodes labelled ``0..N-1``.
        ``G.graph["name"]`` is set to ``name``.

    Raises:
        ValueError: For an unknown topology or an odd ``k`` with WS/BA.
    """
    if name in ("WS", "BA") and k % 2 != 0:
        raise ValueError(f"{name} requires an even mean degree k, got k={k}")
    if name == "ER":
        G = nx.erdos_renyi_graph(N, k / (N - 1), seed=seed)
    elif name == "WS":
        G = nx.watts_strogatz_graph(N, k, ws_p, seed=seed)
        G.graph["p"] = ws_p
    elif name == "BA":
        G = nx.barabasi_albert_graph(N, k // 2, seed=seed)
    elif name == "RGG":
        G = random_geometric_graph(N, float(np.sqrt(k / (np.pi * N))), seed, rgg_periodic)
    else:
        raise ValueError(f"unknown topology {name!r}; expected one of {TOPOLOGY_ORDER}")
    G.graph["name"] = name
    G.graph["target_k"] = k
    return G


def make_networks(
    N: int, k: int, seed: int, ws_p: float = 0.1, rgg_periodic: bool = True
) -> dict[str, nx.Graph]:
    """Build the four topologies (ER, WS, BA, RGG) with matched mean degree.

    Each topology receives its own child seed derived from ``seed`` via
    :class:`numpy.random.SeedSequence`, so results are reproducible and the
    graphs are statistically independent.

    Args:
        N: Number of nodes in every graph.
        k: Target mean degree (even).
        seed: Master seed.
        ws_p: Watts-Strogatz rewiring probability (default 0.1).
        rgg_periodic: Use a periodic (torus) RGG (default True).

    Returns:
        Dict mapping topology name to graph, in the order ER, WS, BA, RGG.
    """
    seeds = _child_seeds(seed, len(TOPOLOGY_ORDER))
    return {
        name: make_network(name, N, k, s, ws_p=ws_p, rgg_periodic=rgg_periodic)
        for name, s in zip(TOPOLOGY_ORDER, seeds)
    }


def adjacency(G: nx.Graph) -> sp.csr_array:
    """Return the symmetric adjacency matrix in CSR format (float64), node order 0..N-1."""
    return nx.to_scipy_sparse_array(G, nodelist=range(G.number_of_nodes()), format="csr", dtype=float)


def largest_adjacency_eigenvalue(G: nx.Graph) -> float:
    """Largest eigenvalue Lambda_max of the adjacency matrix (Lanczos, ``eigsh``)."""
    A = adjacency(G)
    v0 = np.ones(A.shape[0])  # deterministic start vector
    return float(spla.eigsh(A, k=1, which="LA", v0=v0, return_eigenvectors=False)[0])


def largest_nonbacktracking_eigenvalue(G: nx.Graph) -> float:
    """Largest eigenvalue of the Hashimoto non-backtracking matrix B.

    Uses the Ihara-Bass identity: the non-trivial spectrum of B equals that of
    the 2N x 2N matrix ``[[A, I - D], [I, 0]]``, where D is the diagonal degree
    matrix (Krzakala et al., PNAS 2013). 1/lambda_NB is the message-passing
    estimate of the SIR transmissibility threshold (Karrer, Newman &
    Zdeborova, PRL 2014).

    Returns:
        The leading (real, Perron) eigenvalue; 0.0 for a forest.
    """
    A = adjacency(G)
    n = A.shape[0]
    deg = np.asarray(A.sum(axis=1)).ravel()
    I = sp.identity(n, format="csr")
    M = sp.block_array([[A, I - sp.diags_array(deg)], [I, None]], format="csr")
    vals = spla.eigs(M, k=1, which="LR", v0=np.ones(2 * n), return_eigenvectors=False)
    return max(float(np.real(vals[0])), 0.0)


def degree_moments(G: nx.Graph) -> tuple[float, float]:
    """Return the first two degree moments (<k>, <k^2>)."""
    deg = np.fromiter((d for _, d in G.degree()), dtype=float, count=G.number_of_nodes())
    return float(deg.mean()), float((deg**2).mean())


def describe(G: nx.Graph) -> dict[str, float]:
    """Structural summary of a network.

    Args:
        G: Undirected graph.

    Returns:
        Dict with keys

        * ``N``, ``edges``
        * ``mean_degree`` - <k>
        * ``k2_over_k`` - <k^2>/<k> (mean degree of a neighbour)
        * ``clustering`` - average local clustering coefficient
        * ``giant_fraction`` - size of the largest connected component / N
        * ``lambda_max`` - largest adjacency eigenvalue
        * ``lambda_nb`` - largest non-backtracking eigenvalue
    """
    k1, k2 = degree_moments(G)
    n = G.number_of_nodes()
    giant = max((len(c) for c in nx.connected_components(G)), default=0)
    return {
        "N": n,
        "edges": G.number_of_edges(),
        "mean_degree": k1,
        "k2_over_k": k2 / k1 if k1 > 0 else float("nan"),
        "clustering": nx.average_clustering(G),
        "giant_fraction": giant / n,
        "lambda_max": largest_adjacency_eigenvalue(G),
        "lambda_nb": largest_nonbacktracking_eigenvalue(G),
    }


def comparison_table(
    networks: dict[str, nx.Graph], csv_path: str | Path | None = None
) -> pd.DataFrame:
    """Tabulate :func:`describe` for several networks.

    Args:
        networks: Mapping topology name -> graph.
        csv_path: If given, the table is also written to this CSV file.

    Returns:
        DataFrame indexed by topology name, one column per descriptor.
    """
    df = pd.DataFrame({name: describe(G) for name, G in networks.items()}).T
    df.index.name = "topology"
    df[["N", "edges"]] = df[["N", "edges"]].astype(int)
    if csv_path is not None:
        Path(csv_path).parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(csv_path)
    return df
