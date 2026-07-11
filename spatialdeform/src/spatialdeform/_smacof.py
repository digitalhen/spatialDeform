"""Reusable spatially and temporally constrained SMACOF solver."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.spatial.distance import cdist

try:
    from _spatialdeform_rust import (
        smacof_majorization as _rust_majorization,
        weighted_stress as _rust_stress,
    )
except ImportError:  # pragma: no cover - exercised in pure-Python wheel jobs
    _rust_majorization = None
    _rust_stress = None


def rust_available() -> bool:
    """Return whether the optional Rust SMACOF kernel is installed."""
    return _rust_majorization is not None


def spatial_smacof(
    dissimilarities: Any,
    reference_coordinates: Any,
    *,
    pair_weights: Any | None = None,
    coordinate_weights: float | Any = 0.0,
    previous_coordinates: Any | None = None,
    temporal_weight: float = 0.0,
    init: Any | None = None,
    max_iter: int = 300,
    tol: float | None = 1e-6,
    backend: str = "auto",
) -> tuple[np.ndarray, int]:
    """Minimize weighted metric stress with coordinate constraints.

    The optimized objective is

    ``sum(i<j) w_ij (||x_i-x_j||-delta_ij)^2``
    ``+ sum(i) a_i ||x_i-g_i||^2``
    ``+ beta sum(i) ||x_i-p_i||^2``.

    ``backend="auto"`` uses the optional Rust kernel when installed and falls
    back to NumPy/SciPy otherwise. Pass ``"rust"`` to require acceleration or
    ``"python"`` for reproducible benchmarking. ``tol=None`` disables early
    stopping, which is useful for callers that need a fixed iteration count.
    """
    delta = np.asarray(dissimilarities, dtype=float)
    geographic = np.asarray(reference_coordinates, dtype=float)
    if delta.ndim != 2 or delta.shape[0] != delta.shape[1]:
        raise ValueError("dissimilarities must be a square matrix")
    n = len(delta)
    if geographic.shape != (n, 2):
        raise ValueError("reference_coordinates must have shape (n_samples, 2)")
    if not np.isfinite(delta).all() or np.any(delta < 0):
        raise ValueError("dissimilarities must be finite and non-negative")

    uniform_weights = pair_weights is None
    weights = None if uniform_weights else np.asarray(pair_weights, dtype=float).copy()
    if weights is not None:
        if weights.shape != delta.shape:
            raise ValueError("pair_weights must match dissimilarities")
        if not np.isfinite(weights).all() or np.any(weights < 0):
            raise ValueError("pair_weights must be finite and non-negative")
        np.fill_diagonal(weights, 0.0)

    anchors = np.asarray(coordinate_weights, dtype=float)
    if anchors.ndim == 0:
        anchors = np.full(n, float(anchors))
    if anchors.shape != (n,) or not np.isfinite(anchors).all() or np.any(anchors < 0):
        raise ValueError("coordinate_weights must be non-negative scalar or length n")
    if not np.isfinite(temporal_weight) or temporal_weight < 0:
        raise ValueError("temporal_weight must be non-negative and finite")
    if not isinstance(max_iter, int) or max_iter < 1:
        raise ValueError("max_iter must be a positive integer")
    if tol is not None and (not np.isfinite(tol) or tol < 0):
        raise ValueError("tol must be non-negative, finite, or None")
    if backend not in {"auto", "rust", "python"}:
        raise ValueError("backend must be one of {'auto', 'rust', 'python'}")
    if backend == "rust" and _rust_majorization is None:
        raise RuntimeError(
            "Rust acceleration is not installed; install spatialdeform[rust]"
        )
    use_rust = backend != "python" and _rust_majorization is not None

    previous = None
    if previous_coordinates is not None:
        previous = np.asarray(previous_coordinates, dtype=float)
        if previous.shape != (n, 2):
            raise ValueError("previous_coordinates must have shape (n_samples, 2)")

    x = geographic.copy() if init is None else np.asarray(init, dtype=float).copy()
    if x.shape != (n, 2):
        raise ValueError("init must have shape (n_samples, 2)")

    temporal = float(temporal_weight) if previous is not None else 0.0
    diagonal = anchors + temporal
    factor = None
    uniform_system_diagonal = None
    if uniform_weights:
        ridge = max(float(n - 1), 1.0) * 1e-12
        uniform_system_diagonal = n + diagonal + ridge
    else:
        laplacian = np.diag(weights.sum(axis=1)) - weights
        ridge = max(float(np.max(np.diag(laplacian))), 1.0) * 1e-12
        system = laplacian + np.diag(diagonal + ridge)
        factor = cho_factor(system, check_finite=False)
    constant = anchors[:, None] * geographic
    if previous is not None and temporal > 0:
        constant = constant + temporal * previous

    previous_stress = _stress(x, delta, weights, use_rust)
    unanchored = not np.any(diagonal > 0)
    for iteration in range(1, max_iter + 1):
        majorized = _majorization(x, delta, weights, use_rust)
        right_hand_side = majorized + constant
        if uniform_weights and unanchored:
            updated = right_hand_side / max(n, 1)
        elif uniform_weights:
            inverse_diagonal = 1.0 / uniform_system_diagonal
            scaled = inverse_diagonal[:, np.newaxis] * right_hand_side
            denominator = 1.0 - inverse_diagonal.sum()
            correction = scaled.sum(axis=0) / denominator
            updated = scaled + inverse_diagonal[:, np.newaxis] * correction
        else:
            updated = cho_solve(factor, right_hand_side, check_finite=False)
        if unanchored:
            updated += geographic.mean(axis=0) - updated.mean(axis=0)
        current_stress = _stress(updated, delta, weights, use_rust)
        relative_change = abs(previous_stress - current_stress) / max(
            previous_stress, 1e-12
        )
        x = updated
        if tol is not None and relative_change <= tol:
            return x, iteration
        previous_stress = current_stress
    return x, max_iter


def _majorization(
    coordinates: np.ndarray,
    target: np.ndarray,
    weights: np.ndarray | None,
    use_rust: bool,
) -> np.ndarray:
    if use_rust:
        result = _rust_majorization(
            np.ascontiguousarray(coordinates),
            np.ascontiguousarray(target),
            None if weights is None else np.ascontiguousarray(weights),
        )
        return np.asarray(result)
    distances = cdist(coordinates, coordinates)
    with np.errstate(divide="ignore", invalid="ignore"):
        numerator = target if weights is None else weights * target
        ratio = np.where(distances > 1e-12, numerator / distances, 0.0)
    b = -ratio
    b[np.diag_indices(len(coordinates))] = ratio.sum(axis=1)
    return b @ coordinates


def _stress(
    coordinates: np.ndarray,
    target: np.ndarray,
    weights: np.ndarray | None,
    use_rust: bool,
) -> float:
    if use_rust:
        return float(
            _rust_stress(
                np.ascontiguousarray(coordinates),
                np.ascontiguousarray(target),
                None if weights is None else np.ascontiguousarray(weights),
            )
        )
    distances = cdist(coordinates, coordinates)
    return _raw_stress_from_distances(distances, target, weights)


def _raw_stress_from_distances(
    distances: np.ndarray,
    target: np.ndarray,
    weights: np.ndarray | None,
) -> float:
    residual = distances - target
    weighted = residual**2 if weights is None else weights * residual**2
    return float(np.sum(np.triu(weighted, 1)))
