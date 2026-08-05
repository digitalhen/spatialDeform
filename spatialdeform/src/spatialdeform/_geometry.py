"""Apply a node displacement field to line geometry vertices."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from scipy.spatial import cKDTree
from shapely.geometry import LineString, MultiLineString


def make_displacement_transform(
    original_nodes: np.ndarray,
    deformed_nodes: np.ndarray,
    *,
    n_neighbors: int,
    power: float,
) -> Callable[[np.ndarray], np.ndarray]:
    if n_neighbors < 1:
        raise ValueError("n_neighbors must be at least 1")
    if not np.isfinite(power) or power <= 0:
        raise ValueError("displacement_power must be positive")
    tree = cKDTree(original_nodes)
    displacement = deformed_nodes - original_nodes
    k = min(n_neighbors, len(original_nodes))
    coordinate_scale = max(float(np.ptp(original_nodes, axis=0).max()), 1.0)
    exact_tolerance = coordinate_scale * 1e-10

    def transform(coordinates: np.ndarray) -> np.ndarray:
        xy = np.asarray(coordinates, dtype=float)[:, :2]
        distances, indices = tree.query(xy, k=k)
        if k == 1:
            distances = distances[:, None]
            indices = indices[:, None]
        result = xy.copy()
        exact = distances[:, 0] <= exact_tolerance
        if np.any(exact):
            result[exact] += displacement[indices[exact, 0]]
        remaining = ~exact
        if np.any(remaining):
            local_distances = np.maximum(distances[remaining], exact_tolerance)
            weights = local_distances ** (-power)
            weights /= weights.sum(axis=1, keepdims=True)
            local_displacements = displacement[indices[remaining]]
            result[remaining] += np.einsum("ij,ijk->ik", weights, local_displacements)
        return result

    return transform


def deform_geometry(
    geometry: LineString | MultiLineString,
    transform: Callable[[np.ndarray], np.ndarray],
) -> LineString | MultiLineString:
    if isinstance(geometry, LineString):
        return _deform_line(geometry, transform)
    return MultiLineString([_deform_line(part, transform) for part in geometry.geoms])


def _deform_line(
    line: LineString, transform: Callable[[np.ndarray], np.ndarray]
) -> LineString:
    coordinates = np.asarray(line.coords, dtype=float)
    warped_xy = transform(coordinates)
    if coordinates.shape[1] > 2:
        warped = np.column_stack([warped_xy, coordinates[:, 2:]])
    else:
        warped = warped_xy
    return LineString(warped)
