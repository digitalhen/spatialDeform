"""Embedding backends used by :class:`spatialdeform.SpatialDeformer`."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.linalg import cho_factor, cho_solve, orthogonal_procrustes
from scipy.spatial.distance import cdist


@dataclass(frozen=True)
class EmbeddingResult:
    coordinates: np.ndarray
    scale: float
    stress: float
    normalized_stress: float
    n_iter: int


def embed_graph_distances(
    graph_distances: np.ndarray,
    geographic: np.ndarray,
    *,
    backend: str,
    n_components: int,
    scale: str | float,
    geo_weight: float,
    spatial_weight: str,
    spatial_bandwidth: float | None,
    max_iter: int,
    tol: float,
) -> EmbeddingResult:
    if n_components != 2:
        raise ValueError("SpatialDeformer currently requires n_components=2")
    geographic_distances = cdist(geographic, geographic)
    fitted_scale = _resolve_scale(scale, graph_distances, geographic_distances)
    target = fitted_scale * graph_distances
    weights = pair_weights(
        geographic_distances,
        method=spatial_weight,
        bandwidth=spatial_bandwidth,
    )

    if backend == "mds":
        coordinates, n_iter = regularized_smacof(
            target,
            weights,
            geographic,
            geo_weight=geo_weight,
            max_iter=max_iter,
            tol=tol,
        )
    elif backend == "isomap":
        coordinates = isomap_embedding(
            target,
            geographic,
            geo_weight=geo_weight,
            n_components=n_components,
        )
        n_iter = 1
    else:
        raise ValueError("backend must be one of {'mds', 'isomap'}")

    stress = raw_stress(coordinates, target, weights)
    denominator = float(np.sum(np.triu(weights * target**2, 1)))
    normalized = stress / denominator if denominator > 0 else 0.0
    return EmbeddingResult(
        coordinates=coordinates,
        scale=fitted_scale,
        stress=stress,
        normalized_stress=normalized,
        n_iter=n_iter,
    )


def _resolve_scale(
    scale: str | float,
    graph_distances: np.ndarray,
    geographic_distances: np.ndarray,
) -> float:
    if isinstance(scale, str):
        if scale != "auto":
            raise ValueError("scale must be 'auto' or a positive float")
        upper = np.triu_indices_from(graph_distances, 1)
        target = graph_distances[upper]
        geo = geographic_distances[upper]
        denominator = float(np.dot(target, target))
        return float(np.dot(geo, target) / denominator) if denominator > 0 else 1.0
    fitted = float(scale)
    if not np.isfinite(fitted) or fitted <= 0:
        raise ValueError("scale must be 'auto' or a positive float")
    return fitted


def pair_weights(
    geographic_distances: np.ndarray,
    *,
    method: str,
    bandwidth: float | None,
) -> np.ndarray:
    n = len(geographic_distances)
    if method == "uniform":
        weights = np.ones((n, n), dtype=float)
    else:
        positive = geographic_distances[geographic_distances > 0]
        fitted_bandwidth = (
            float(bandwidth) if bandwidth is not None else float(np.median(positive))
        )
        if not np.isfinite(fitted_bandwidth) or fitted_bandwidth <= 0:
            raise ValueError("spatial_bandwidth must be a positive finite value")
        ratio = geographic_distances / fitted_bandwidth
        if method == "gaussian":
            weights = np.exp(-0.5 * ratio**2)
        elif method == "inverse":
            weights = 1.0 / (1.0 + ratio)
        else:
            raise ValueError(
                "spatial_weight must be one of {'uniform', 'gaussian', 'inverse'}"
            )
    np.fill_diagonal(weights, 0.0)
    return weights


def regularized_smacof(
    target: np.ndarray,
    weights: np.ndarray,
    geographic: np.ndarray,
    *,
    geo_weight: float,
    max_iter: int,
    tol: float,
) -> tuple[np.ndarray, int]:
    """Minimize weighted stress plus a geographic anchoring penalty."""
    n = len(target)
    v = np.diag(weights.sum(axis=1)) - weights
    mean_pair_weight = float(weights.sum() / max(n, 1))
    geo_coefficient = geo_weight * mean_pair_weight
    ridge = max(float(np.max(np.diag(v))), 1.0) * 1e-12
    system = v + np.eye(n) * (geo_coefficient + ridge)
    factor = cho_factor(system, check_finite=False)
    constant = geo_coefficient * geographic
    x = geographic.astype(float, copy=True)
    previous = raw_stress(x, target, weights)
    diagonal = np.diag_indices(n)

    for iteration in range(1, max_iter + 1):
        distances = cdist(x, x)
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = np.where(distances > 1e-12, weights * target / distances, 0.0)
        b = -ratio
        b[diagonal] = ratio.sum(axis=1)
        updated = cho_solve(factor, b @ x + constant, check_finite=False)
        if geo_coefficient == 0:
            updated += geographic.mean(axis=0) - updated.mean(axis=0)
        current = raw_stress(updated, target, weights)
        relative_change = abs(previous - current) / max(previous, 1e-12)
        x = updated
        if relative_change <= tol:
            return x, iteration
        previous = current
    return x, max_iter


def isomap_embedding(
    target: np.ndarray,
    geographic: np.ndarray,
    *,
    geo_weight: float,
    n_components: int,
) -> np.ndarray:
    """Classical Isomap embedding of already-geodesic graph distances.

    The input distances already come from shortest paths over the supplied
    edge graph, so this implements Isomap's classical-scaling stage directly.
    """
    n = len(target)
    centering = np.eye(n) - np.ones((n, n)) / n
    gram = -0.5 * centering @ (target**2) @ centering
    eigenvalues, eigenvectors = np.linalg.eigh(gram)
    order = np.argsort(eigenvalues)[::-1]
    positive = np.maximum(eigenvalues[order[:n_components]], 0.0)
    embedding = eigenvectors[:, order[:n_components]] * np.sqrt(positive)
    if embedding.shape[1] < n_components:
        embedding = np.pad(embedding, ((0, 0), (0, n_components - embedding.shape[1])))

    embedding_centered = embedding - embedding.mean(axis=0)
    geographic_centered = geographic - geographic.mean(axis=0)
    rotation, _ = orthogonal_procrustes(embedding_centered, geographic_centered)
    aligned = embedding_centered @ rotation + geographic.mean(axis=0)
    blend = geo_weight / (1.0 + geo_weight)
    return (1.0 - blend) * aligned + blend * geographic


def raw_stress(
    coordinates: np.ndarray, target: np.ndarray, weights: np.ndarray
) -> float:
    residual = cdist(coordinates, coordinates) - target
    return float(np.sum(np.triu(weights * residual**2, 1)))
