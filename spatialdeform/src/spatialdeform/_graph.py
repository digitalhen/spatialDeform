"""GeoDataFrame topology extraction and graph-distance utilities."""

from __future__ import annotations

from collections.abc import Hashable
from dataclasses import dataclass

import geopandas as gpd
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components, dijkstra
from shapely.geometry import LineString, MultiLineString


@dataclass(frozen=True)
class GraphData:
    node_ids: np.ndarray
    coordinates: np.ndarray
    edge_indices: np.ndarray


def prepare_working_edges(
    edges: gpd.GeoDataFrame,
    *,
    auto_project: bool,
) -> tuple[gpd.GeoDataFrame, object | None]:
    """Return a copy in a planar working CRS and that CRS."""
    if not isinstance(edges, gpd.GeoDataFrame):
        raise TypeError("X must be a geopandas.GeoDataFrame")
    if edges.empty:
        raise ValueError("X must contain at least one edge")
    if edges.geometry.isna().any() or edges.geometry.is_empty.any():
        raise ValueError("Edge geometries must be non-empty")
    allowed = edges.geom_type.isin(["LineString", "MultiLineString"])
    if not bool(allowed.all()):
        bad = sorted(set(edges.geom_type[~allowed].tolist()))
        raise TypeError(
            f"Only LineString and MultiLineString edges are supported; got {bad}"
        )

    working = edges.copy()
    crs = working.crs
    if crs is not None and crs.is_geographic:
        if not auto_project:
            raise ValueError(
                "A geographic CRS cannot be optimized as planar coordinates; "
                "set auto_project=True or project X before fitting"
            )
        metric_crs = working.estimate_utm_crs()
        if metric_crs is None:
            raise ValueError("Could not estimate a metric CRS for X")
        working = working.to_crs(metric_crs)
        crs = metric_crs
    return working, crs


def extract_graph(
    edges: gpd.GeoDataFrame,
    *,
    source: str | None,
    target: str | None,
    node_precision: int,
) -> GraphData:
    """Extract graph nodes from endpoint columns or rounded line endpoints."""
    use_columns = (
        source is not None
        and target is not None
        and source in edges.columns
        and target in edges.columns
    )
    node_to_index: dict[Hashable, int] = {}
    coordinate_sums: list[np.ndarray] = []
    coordinate_counts: list[int] = []
    pairs: list[tuple[int, int]] = []

    def add_node(label: Hashable, coordinate: np.ndarray) -> int:
        try:
            hash(label)
        except TypeError as exc:
            raise TypeError("Source and target identifiers must be hashable") from exc
        index = node_to_index.get(label)
        if index is None:
            index = len(node_to_index)
            node_to_index[label] = index
            coordinate_sums.append(coordinate.astype(float, copy=True))
            coordinate_counts.append(1)
        else:
            coordinate_sums[index] += coordinate
            coordinate_counts[index] += 1
        return index

    for row_number, (_, row) in enumerate(edges.iterrows()):
        start, end = geometry_endpoints(row.geometry)
        if use_columns:
            source_id = row[source]  # type: ignore[index]
            target_id = row[target]  # type: ignore[index]
            if source_id is None or target_id is None:
                raise ValueError(
                    f"Missing source/target identifier on edge {row_number}"
                )
            source_missing = np.asarray(source_id != source_id)
            target_missing = np.asarray(target_id != target_id)
            if (
                source_missing.ndim == 0
                and bool(source_missing)
                or target_missing.ndim == 0
                and bool(target_missing)
            ):
                raise ValueError(
                    f"Missing source/target identifier on edge {row_number}"
                )
        else:
            source_id = tuple(np.round(start, node_precision))
            target_id = tuple(np.round(end, node_precision))
        a = add_node(source_id, start)
        b = add_node(target_id, end)
        if a == b:
            raise ValueError(
                f"Self-loop on edge {row_number} does not define a usable line edge"
            )
        pairs.append((a, b))

    coordinates = np.vstack(
        [
            total / count
            for total, count in zip(coordinate_sums, coordinate_counts, strict=True)
        ]
    )
    node_ids = np.empty(len(node_to_index), dtype=object)
    node_ids[:] = list(node_to_index)
    return GraphData(
        node_ids=node_ids,
        coordinates=coordinates,
        edge_indices=np.asarray(pairs, dtype=int),
    )


def geometry_endpoints(
    geometry: LineString | MultiLineString,
) -> tuple[np.ndarray, np.ndarray]:
    if isinstance(geometry, LineString):
        coords = np.asarray(geometry.coords, dtype=float)
        return coords[0, :2], coords[-1, :2]
    parts = list(geometry.geoms)
    if not parts:
        raise ValueError("MultiLineString geometry must contain at least one part")
    first = np.asarray(parts[0].coords, dtype=float)[0, :2]
    last = np.asarray(parts[-1].coords, dtype=float)[-1, :2]
    return first, last


def shortest_path_distances(
    n_nodes: int,
    edge_indices: np.ndarray,
    costs: np.ndarray,
    *,
    directed: bool,
    directed_policy: str,
) -> np.ndarray:
    """Build a sparse cost graph and return symmetric all-pairs distances."""
    best: dict[tuple[int, int], float] = {}
    for (a, b), cost in zip(edge_indices, costs, strict=True):
        key = (int(a), int(b))
        best[key] = min(best.get(key, np.inf), float(cost))
        if not directed:
            reverse = (int(b), int(a))
            best[reverse] = min(best.get(reverse, np.inf), float(cost))

    rows = np.fromiter((key[0] for key in best), dtype=int)
    cols = np.fromiter((key[1] for key in best), dtype=int)
    data = np.fromiter(best.values(), dtype=float)
    graph = csr_matrix((data, (rows, cols)), shape=(n_nodes, n_nodes))

    undirected_graph = graph.maximum(graph.T)
    component_count = connected_components(
        undirected_graph, directed=False, return_labels=False
    )
    if component_count != 1:
        raise ValueError(
            f"The edge network has {component_count} disconnected components; "
            "fit each component separately or connect the graph"
        )

    distances = dijkstra(graph, directed=directed)
    if not directed:
        return distances
    return symmetrize_directed(distances, policy=directed_policy)


def shortest_path_pairs(
    n_nodes: int,
    edge_indices: np.ndarray,
    costs: np.ndarray,
    pairs: np.ndarray,
) -> np.ndarray:
    """Return undirected shortest-path distances for requested pairs only.

    Sources are grouped before Dijkstra so sparse observations never force an
    all-pairs matrix allocation.
    """
    best: dict[tuple[int, int], float] = {}
    for (a, b), cost in zip(edge_indices, costs, strict=True):
        for source, target in ((int(a), int(b)), (int(b), int(a))):
            best[(source, target)] = min(
                best.get((source, target), np.inf), float(cost)
            )
    rows = np.fromiter((key[0] for key in best), dtype=int)
    cols = np.fromiter((key[1] for key in best), dtype=int)
    graph = csr_matrix(
        (np.fromiter(best.values(), dtype=float), (rows, cols)),
        shape=(n_nodes, n_nodes),
    )
    requested = np.asarray(pairs, dtype=int)
    result = np.empty(len(requested), dtype=float)
    for source in np.unique(requested[:, 0]):
        positions = np.flatnonzero(requested[:, 0] == source)
        distances = dijkstra(graph, indices=int(source), directed=False)
        result[positions] = distances[requested[positions, 1]]
    return result


def symmetrize_directed(distances: np.ndarray, *, policy: str) -> np.ndarray:
    reverse = distances.T
    both = np.isfinite(distances) & np.isfinite(reverse)
    either = np.isfinite(distances) | np.isfinite(reverse)
    result = np.full_like(distances, np.inf)
    if policy == "mean":
        result[both] = (distances[both] + reverse[both]) / 2.0
    elif policy == "min":
        result[both] = np.minimum(distances[both], reverse[both])
    elif policy == "max":
        result[both] = np.maximum(distances[both], reverse[both])
    else:
        raise ValueError("directed_policy must be one of {'mean', 'min', 'max'}")
    only_forward = np.isfinite(distances) & ~np.isfinite(reverse)
    only_reverse = ~np.isfinite(distances) & np.isfinite(reverse)
    result[only_forward] = distances[only_forward]
    result[only_reverse] = reverse[only_reverse]
    result[~either] = np.inf
    np.fill_diagonal(result, 0.0)
    if not np.isfinite(result).all():
        raise ValueError("Directed travel costs do not connect every pair of nodes")
    return result
