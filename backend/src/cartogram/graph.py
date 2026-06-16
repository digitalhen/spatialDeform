"""Graph helpers: node indexing and all-pairs shortest travel times."""

from __future__ import annotations

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

from .schemas import BusNetwork


def node_index(net: BusNetwork) -> dict[str, int]:
    return {n["id"]: i for i, n in enumerate(net["nodes"])}


def edge_endpoints(net: BusNetwork) -> tuple[list[tuple[int, int]], list[int]]:
    """Resolve edges to (a, b) node-index pairs. Returns the index pairs and the
    indices of edges kept (those with both endpoints present)."""
    idx = node_index(net)
    pairs: list[tuple[int, int]] = []
    kept: list[int] = []
    for i, e in enumerate(net["edges"]):
        a = idx.get(e["source"])
        b = idx.get(e["target"])
        if a is None or b is None:
            continue
        pairs.append((a, b))
        kept.append(i)
    return pairs, kept


def lonlat_array(net: BusNetwork) -> np.ndarray:
    return np.array([[float(n["lon"]), float(n["lat"])] for n in net["nodes"]], dtype=float)


def shortest_path_matrix(n: int, edges_ab, weights: np.ndarray) -> np.ndarray:
    """All-pairs shortest travel time over a directed graph, symmetrised. Any
    unreachable pair is filled with 1.5x the largest finite distance."""
    rows = [a for a, _ in edges_ab]
    cols = [b for _, b in edges_ab]
    graph = csr_matrix((weights, (rows, cols)), shape=(n, n))
    d = dijkstra(graph, directed=True)
    # Symmetrise by nearest reachable direction: robust to one-way edges where
    # the reverse path is unreachable (an average would propagate inf).
    d = np.minimum(d, d.T)
    finite = d[np.isfinite(d)]
    fill = (finite.max() * 1.5) if finite.size else 1.0
    d[~np.isfinite(d)] = fill
    np.fill_diagonal(d, 0.0)
    return d


def landmark_distances(n: int, edges_ab, weights: np.ndarray, landmark_idx) -> np.ndarray:
    """Symmetric shortest travel time from every node to each landmark, shape
    (n, L). Computed with L-source Dijkstra on the graph and its transpose
    (min of the two directions), so it scales to ~20k nodes."""
    rows = [a for a, _ in edges_ab]
    cols = [b for _, b in edges_ab]
    g = csr_matrix((weights, (rows, cols)), shape=(n, n))
    d_from = dijkstra(g, directed=True, indices=landmark_idx)          # landmark -> node
    d_to = dijkstra(g.T.tocsr(), directed=True, indices=landmark_idx)  # node -> landmark
    d = np.minimum(d_from, d_to)
    finite = d[np.isfinite(d)]
    fill = (finite.max() * 1.5) if finite.size else 1.0
    d[~np.isfinite(d)] = fill
    return d.T  # (n, L)


def degree(net: BusNetwork) -> np.ndarray:
    """Undirected degree per node (in network node order)."""
    idx = node_index(net)
    deg = np.zeros(len(net["nodes"]))
    for e in net["edges"]:
        a = idx.get(e["source"])
        b = idx.get(e["target"])
        if a is None or b is None:
            continue
        deg[a] += 1
        deg[b] += 1
    return deg
