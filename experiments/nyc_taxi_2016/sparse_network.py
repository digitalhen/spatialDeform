"""NYC adapter for sparse coordinate-to-road-network observations.

This module deliberately contains the taxi-specific work.  SpatialDeform only
receives generic node pairs, target metric values and weights.
"""

from __future__ import annotations

from dataclasses import dataclass

import geopandas as gpd
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from spatialdeform._graph import shortest_path_pairs

from spatialdeform import SpatialDeformer


@dataclass(frozen=True)
class SparseOD:
    """Independent canonical-hour observations ready for ``fit_sparse``."""

    observations: pd.DataFrame
    snap_audit: pd.DataFrame


def filter_trips_to_boundary(
    trips: pd.DataFrame, boundary: gpd.GeoDataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Retain trips whose pickup and drop-off both fall inside Manhattan."""
    required = {
        "pickup_longitude",
        "pickup_latitude",
        "dropoff_longitude",
        "dropoff_latitude",
    }
    missing = required.difference(trips.columns)
    if missing:
        raise ValueError(f"trips missing boundary fields: {sorted(missing)}")
    if boundary.crs is None:
        raise ValueError("boundary requires a CRS")
    footprint = boundary.to_crs("EPSG:4326").geometry
    polygon = (
        footprint.union_all()
        if hasattr(footprint, "union_all")
        else footprint.unary_union
    )
    pickup = gpd.GeoSeries(
        gpd.points_from_xy(trips.pickup_longitude, trips.pickup_latitude),
        crs="EPSG:4326",
        index=trips.index,
    )
    dropoff = gpd.GeoSeries(
        gpd.points_from_xy(trips.dropoff_longitude, trips.dropoff_latitude),
        crs="EPSG:4326",
        index=trips.index,
    )
    selected = pickup.within(polygon) & dropoff.within(polygon)
    audit = pd.DataFrame(
        {
            "pre_boundary_rows": [len(trips)],
            "inside_boundary_rows": [int(selected.sum())],
        }
    )
    return trips.loc[selected].copy(), audit


def snap_trip_coordinates(
    trips: pd.DataFrame, nodes: gpd.GeoDataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Snap raw WGS84 pickup/drop-off coordinates to nearest OSM node IDs."""
    needed = {
        "pickup_longitude",
        "pickup_latitude",
        "dropoff_longitude",
        "dropoff_latitude",
        "pickup_at",
        "duration_s",
    }
    missing = needed.difference(trips.columns)
    if missing:
        raise ValueError(f"trips missing coordinate contract: {sorted(missing)}")
    if nodes.crs is None:
        raise ValueError("nodes require a CRS for coordinate snapping")
    xy = np.column_stack([nodes.geometry.x, nodes.geometry.y])
    tree = cKDTree(xy)
    pickup_xy = trips[["pickup_longitude", "pickup_latitude"]].to_numpy(float)
    dropoff_xy = trips[["dropoff_longitude", "dropoff_latitude"]].to_numpy(float)
    valid = np.isfinite(pickup_xy).all(1) & np.isfinite(dropoff_xy).all(1)
    selected = trips.loc[valid].copy()
    pickup_points = gpd.GeoSeries(
        gpd.points_from_xy(pickup_xy[valid, 0], pickup_xy[valid, 1]), crs="EPSG:4326"
    ).to_crs(nodes.crs)
    dropoff_points = gpd.GeoSeries(
        gpd.points_from_xy(dropoff_xy[valid, 0], dropoff_xy[valid, 1]), crs="EPSG:4326"
    ).to_crs(nodes.crs)
    pickup_distance, pickup_index = tree.query(
        np.column_stack([pickup_points.x, pickup_points.y])
    )
    dropoff_distance, dropoff_index = tree.query(
        np.column_stack([dropoff_points.x, dropoff_points.y])
    )
    selected["origin"] = nodes.iloc[pickup_index]["node_id"].to_numpy()
    selected["destination"] = nodes.iloc[dropoff_index]["node_id"].to_numpy()
    selected["pickup_snap_distance_m"] = pickup_distance
    selected["dropoff_snap_distance_m"] = dropoff_distance
    audit = pd.DataFrame(
        {
            "input_rows": [len(trips)],
            "coordinate_valid_rows": [int(valid.sum())],
            "median_pickup_snap_distance_m": [
                float(np.median(pickup_distance)) if len(pickup_distance) else np.nan
            ],
            "median_dropoff_snap_distance_m": [
                float(np.median(dropoff_distance)) if len(dropoff_distance) else np.nan
            ],
        }
    )
    return selected, audit


def canonical_sparse_observations(
    snapped: pd.DataFrame, *, metres_per_second: float
) -> pd.DataFrame:
    """Aggregate 168 independent hourly slots and reciprocal pair constraints.

    The duration-derived target is calibrated to metres, permitting road-edge
    baseline constraints and taxi observations to share one stress objective.
    """
    if not np.isfinite(metres_per_second) or metres_per_second <= 0:
        raise ValueError("metres_per_second must be positive and finite")
    frame = snapped.copy()
    frame["pickup_at"] = pd.to_datetime(frame["pickup_at"], errors="coerce")
    frame = frame.loc[
        frame["pickup_at"].notna()
        & frame["duration_s"].gt(0)
        & frame["origin"].ne(frame["destination"])
    ].copy()
    frame["weekday"] = frame["pickup_at"].dt.dayofweek.astype(np.int8)
    frame["hour"] = frame["pickup_at"].dt.hour.astype(np.int8)
    directed = frame.groupby(
        ["weekday", "hour", "origin", "destination"], as_index=False
    ).agg(value=("duration_s", "median"), weight=("duration_s", "size"))
    # Euclidean target geometry is symmetric: count-weighted reciprocal median.
    directed["a"] = directed[["origin", "destination"]].min(axis=1)
    directed["b"] = directed[["origin", "destination"]].max(axis=1)
    directed["weighted_value"] = directed["value"] * directed["weight"]
    symmetric = directed.groupby(["weekday", "hour", "a", "b"], as_index=False).agg(
        weighted_value=("weighted_value", "sum"), weight=("weight", "sum")
    )
    symmetric["value"] = (
        symmetric.pop("weighted_value") / symmetric["weight"] * metres_per_second
    )
    return symmetric.rename(columns={"a": "source", "b": "target"})[
        ["weekday", "hour", "source", "target", "value", "weight"]
    ]


def regularize_observations_against_network(
    observations: pd.DataFrame,
    nodes: gpd.GeoDataFrame,
    edges: gpd.GeoDataFrame,
    *,
    prior_count: float = 3.0,
    lower_quantile: float = 0.01,
    upper_quantile: float = 0.99,
) -> pd.DataFrame:
    """Shrink sparse impedance ratios toward the network-distance baseline.

    The raw duration-derived target remains available in ``raw_value``.
    Low-count observations receive less influence in both their shrunk target
    and their confidence weight. Ratio clipping is fitted globally so all 168
    independent slots use the same robust bounds.
    """
    required = {"source", "target", "value", "weight"}
    if not required.issubset(observations.columns):
        raise ValueError(
            f"observations are missing fields: {sorted(required - set(observations))}"
        )
    if not np.isfinite(prior_count) or prior_count < 0:
        raise ValueError("prior_count must be finite and non-negative")
    if not (0 <= lower_quantile < upper_quantile <= 1):
        raise ValueError("ratio quantiles must satisfy 0 <= lower < upper <= 1")
    node_lookup = {node: index for index, node in enumerate(nodes.node_id)}
    unique = observations[["source", "target"]].drop_duplicates().reset_index(drop=True)
    try:
        pair_indices = np.asarray(
            [
                (node_lookup[source], node_lookup[target])
                for source, target in zip(unique.source, unique.target, strict=True)
            ],
            dtype=int,
        )
        edge_indices = np.asarray(
            [
                (node_lookup[source], node_lookup[target])
                for source, target in zip(edges.source, edges.target, strict=True)
            ],
            dtype=int,
        )
    except KeyError as exc:
        raise ValueError("observation or edge references a missing node") from exc
    baselines = shortest_path_pairs(
        len(nodes),
        edge_indices,
        np.asarray(edges.length, dtype=float),
        pair_indices,
    )
    unique["baseline_distance"] = baselines
    result = observations.merge(unique, on=["source", "target"], how="left")
    raw_value = result["value"].to_numpy(dtype=float)
    baseline = result["baseline_distance"].to_numpy(dtype=float)
    counts = result["weight"].to_numpy(dtype=float)
    valid = (
        np.isfinite(raw_value)
        & (raw_value > 0)
        & np.isfinite(baseline)
        & (baseline > 0)
        & np.isfinite(counts)
        & (counts > 0)
    )
    if not bool(valid.all()):
        raise ValueError("observations contain invalid targets, counts, or baselines")
    raw_ratio = raw_value / baseline
    lower, upper = np.quantile(raw_ratio, [lower_quantile, upper_quantile])
    lower = min(float(lower), 1.0)
    upper = max(float(upper), 1.0)
    clipped_ratio = np.clip(raw_ratio, lower, upper)
    confidence = (
        counts / (counts + prior_count) if prior_count > 0 else np.ones_like(counts)
    )
    shrunk_ratio = 1.0 + confidence * (clipped_ratio - 1.0)
    result["raw_value"] = raw_value
    result["raw_ratio"] = raw_ratio
    result["clipped_ratio"] = clipped_ratio
    result["shrinkage"] = confidence
    result["count"] = counts.astype(np.int64)
    result["value"] = baseline * shrunk_ratio
    result["weight"] = confidence
    result["ratio_lower_bound"] = lower
    result["ratio_upper_bound"] = upper
    return result


def calibrate_reference_speed(
    snapped: pd.DataFrame, nodes: gpd.GeoDataFrame, edges: gpd.GeoDataFrame
) -> float:
    """Robustly estimate metres/second from observed durations and network paths.

    Only unique observed pairs are routed, grouped by source internally, so the
    result is a sparse targeted calculation rather than all-pairs routing.
    """
    required = {"origin", "destination", "duration_s"}
    if not required.issubset(snapped):
        raise ValueError("snapped trips must contain origin, destination, duration_s")
    node_lookup = {node: index for index, node in enumerate(nodes.node_id)}
    grouped = (
        snapped.loc[snapped.origin.ne(snapped.destination)]
        .groupby(["origin", "destination"], as_index=False)
        .agg(duration_s=("duration_s", "median"))
    )
    pairs = np.asarray(
        [
            (node_lookup[a], node_lookup[b])
            for a, b in zip(grouped.origin, grouped.destination, strict=True)
        ],
        dtype=int,
    )
    edge_pairs = np.asarray(
        [
            (node_lookup[a], node_lookup[b])
            for a, b in zip(edges.source, edges.target, strict=True)
        ],
        dtype=int,
    )
    distances = shortest_path_pairs(
        len(nodes), edge_pairs, np.asarray(edges.length, dtype=float), pairs
    )
    speeds = distances / grouped.duration_s.to_numpy(float)
    speeds = speeds[np.isfinite(speeds) & (speeds > 0)]
    if not len(speeds):
        raise ValueError("No finite routed taxi pairs available to calibrate speed")
    return float(np.median(speeds))


def sparse_slot_report(observations: pd.DataFrame, n_nodes: int) -> pd.DataFrame:
    """Return per-slot observation counts and theoretical pairwise sparsity."""
    report = observations.groupby(["weekday", "hour"], as_index=False).agg(
        unique_pairs=("value", "size"), trip_count=("weight", "sum")
    )
    report["possible_pairs"] = n_nodes * (n_nodes - 1) // 2
    report["observed_fraction"] = report["unique_pairs"] / report["possible_pairs"]
    return report


def fit_all_sparse_slots(
    nodes: gpd.GeoDataFrame,
    edges: gpd.GeoDataFrame,
    observations: pd.DataFrame,
    *,
    geo_weight: float = 0.12,
    edge_weight: float = 1.0,
    displacement_smooth_weight: float = 0.0,
    max_iter: int = 180,
    tol: float = 1e-6,
) -> tuple[np.ndarray, pd.DataFrame]:
    """Fit the 168 slots independently; no previous slot enters any fit."""
    if "length" not in edges:
        raise ValueError("OSM edges must supply their baseline length in metres")
    coordinates: list[np.ndarray] = []
    diagnostics: list[dict[str, float | int]] = []
    for weekday in range(7):
        for hour in range(24):
            slot = observations.loc[
                (observations.weekday == weekday) & (observations.hour == hour)
            ]
            if slot.empty:
                coordinates.append(
                    np.column_stack([nodes.geometry.x, nodes.geometry.y])
                )
                diagnostics.append(
                    {
                        "weekday": weekday,
                        "hour": hour,
                        "observed_pairs": 0,
                        "stress": 0.0,
                        "n_iter": 0,
                    }
                )
                continue
            deformer = SpatialDeformer(
                geo_weight=geo_weight, max_iter=max_iter, tol=tol
            )
            deformer.fit_sparse(
                nodes,
                edges,
                slot,
                edge_weight=edge_weight,
                displacement_smooth_weight=displacement_smooth_weight,
            )
            coordinates.append(deformer.embedding_)
            displacement = deformer.embedding_ - deformer.geographic_coordinates_
            edge_index = {
                node: position for position, node in enumerate(deformer.node_ids_)
            }
            edge_pairs = np.asarray(
                [
                    (edge_index[source], edge_index[target])
                    for source, target in zip(edges.source, edges.target, strict=True)
                ],
                dtype=int,
            )
            local_difference = (
                displacement[edge_pairs[:, 0]] - displacement[edge_pairs[:, 1]]
            )
            diagnostics.append(
                {
                    "weekday": weekday,
                    "hour": hour,
                    "observed_pairs": len(slot),
                    "stress": deformer.stress_,
                    "normalized_stress": deformer.normalized_stress_,
                    "displacement_rms_m": float(
                        np.sqrt(np.mean(np.sum(displacement**2, axis=1)))
                    ),
                    "local_difference_rms_m": float(
                        np.sqrt(np.mean(np.sum(local_difference**2, axis=1)))
                    ),
                    "n_iter": deformer.n_iter_,
                }
            )
    return np.stack(coordinates), pd.DataFrame(diagnostics)
