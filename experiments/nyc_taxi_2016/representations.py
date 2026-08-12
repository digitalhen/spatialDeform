"""PCA and HDBSCAN representations for full-network displacement fields."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.cluster import HDBSCAN
from sklearn.decomposition import PCA

from .config import AnalysisConfig


@dataclass(frozen=True)
class PCAResult:
    name: str
    scores: np.ndarray
    components: np.ndarray
    explained_variance_ratio: np.ndarray
    retained_components: int


def _unit_rms_centered(coordinates: np.ndarray) -> np.ndarray:
    centered = np.asarray(coordinates, dtype=float) - np.mean(coordinates, axis=0)
    scale = float(np.sqrt(np.mean(np.sum(centered**2, axis=1))))
    if not np.isfinite(scale) or scale <= np.finfo(float).eps:
        raise ValueError("Procrustes normalization requires non-zero geometry")
    return centered / scale


def _proper_rotation(moving: np.ndarray, reference: np.ndarray) -> np.ndarray:
    left, _, right = np.linalg.svd(moving.T @ reference)
    rotation = left @ right
    if np.linalg.det(rotation) < 0:
        left[:, -1] *= -1
        rotation = left @ right
    return rotation


def procrustes_shape_displacements(
    coordinates: np.ndarray, reference: np.ndarray
) -> np.ndarray:
    """Remove translation, rotation and isotropic scale from final geometries."""
    values = np.asarray(coordinates, dtype=float)
    reference_shape = _unit_rms_centered(reference)
    if values.ndim != 3 or values.shape[1:] != reference_shape.shape:
        raise ValueError("State coordinates and reference must share (nodes, 2)")
    result = np.empty_like(values, dtype=float)
    for state, configuration in enumerate(values):
        standardized = _unit_rms_centered(configuration)
        rotation = _proper_rotation(standardized, reference_shape)
        result[state] = standardized @ rotation - reference_shape
    return result


def fit_pca(name: str, features: np.ndarray, config: AnalysisConfig) -> PCAResult:
    values = np.asarray(features, dtype=float)
    if values.ndim != 2 or len(values) < 3 or not np.isfinite(values).all():
        raise ValueError("PCA requires a finite 2D array with at least three states")
    maximum = min(config.max_pca_components, *values.shape)
    model = PCA(n_components=maximum, whiten=False, random_state=config.seed)
    scores = model.fit_transform(values)
    cumulative = np.cumsum(model.explained_variance_ratio_)
    retained = min(
        int(np.searchsorted(cumulative, config.variance_target, side="left") + 1),
        maximum,
    )
    return PCAResult(
        name=name,
        scores=scores[:, :retained],
        components=model.components_,
        explained_variance_ratio=model.explained_variance_ratio_,
        retained_components=retained,
    )


def cluster_scores(scores: np.ndarray, config: AnalysisConfig) -> np.ndarray:
    """Fit HDBSCAN without exposing weekday or hour labels."""
    values = np.asarray(scores, dtype=float)
    if len(values) < config.hdbscan_min_cluster_size:
        raise ValueError("Too few states for configured HDBSCAN cluster size")
    model = HDBSCAN(
        min_cluster_size=config.hdbscan_min_cluster_size,
        min_samples=config.hdbscan_min_samples,
        metric="euclidean",
        cluster_selection_method=config.hdbscan_cluster_selection_method,
        allow_single_cluster=False,
        copy=True,
    ).fit(values)
    return model.labels_.astype(int)
