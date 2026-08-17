"""Reusable spatially and temporally constrained SMACOF solver."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import splu
from scipy.spatial.distance import cdist


def spatial_smacof(
    dissimilarities: Any,
    reference_coordinates: Any,
    *,
    pair_weights: Any | None = None,
    coordinate_weights: float | Any = 0.0,
    previous_coordinates: Any | None = None,
    temporal_weight: float = 0.0,
    anchor: str = "rigid",
    init: Any | None = None,
    max_iter: int = 300,
    tol: float | None = 1e-6,
) -> tuple[np.ndarray, int]:
    """Minimize dense all-pairs metric stress with coordinate constraints.

    This low-level helper is an all-pairs building block. For the per-time
    sparse objective with road-edge preservation and neighbouring-displacement
    smoothness, use :meth:`SpatialDeformer.fit_sparse` instead.

    ``anchor="rigid"`` (default) pulls each point toward its reference
    coordinate, so ``coordinate_weights`` resists a uniform expansion of the
    whole configuration. ``anchor="similarity"`` pulls toward the best
    uniformly-scaled, recentred copy of the reference -- the scale is
    re-estimated by Procrustes each iteration -- so overall growth or shrink is
    free and only shape distortion is penalised.

    ``tol=None`` disables early stopping, which is useful for callers that need
    a fixed iteration count.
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
    if anchor not in {"rigid", "similarity"}:
        raise ValueError("anchor must be one of {'rigid', 'similarity'}")
    if not isinstance(max_iter, int) or max_iter < 1:
        raise ValueError("max_iter must be a positive integer")
    if tol is not None and (not np.isfinite(tol) or tol < 0):
        raise ValueError("tol must be non-negative, finite, or None")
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
    temporal_constant = temporal * previous if (previous is not None and temporal > 0) else 0.0
    geographic_centered = geographic - geographic.mean(axis=0)
    geographic_sq = float(np.sum(geographic_centered * geographic_centered))
    scale_anchor = anchor == "similarity" and np.any(anchors > 0) and geographic_sq > 0

    def anchor_constant(current: np.ndarray) -> np.ndarray:
        if not scale_anchor:
            baseline = geographic
        else:
            centered = current - current.mean(axis=0)
            scale = float(np.sum(centered * geographic_centered)) / geographic_sq
            baseline = scale * geographic_centered + current.mean(axis=0)
        return anchors[:, None] * baseline + temporal_constant

    constant = anchor_constant(x)

    previous_stress = _stress(x, delta, weights)
    unanchored = not np.any(diagonal > 0)
    for iteration in range(1, max_iter + 1):
        if scale_anchor:
            constant = anchor_constant(x)
        majorized = _majorization(x, delta, weights)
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
        current_stress = _stress(updated, delta, weights)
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
) -> np.ndarray:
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
) -> float:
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


def sparse_spatial_smacof(
    n_nodes: int,
    pairs: Any,
    dissimilarities: Any,
    reference_coordinates: Any,
    *,
    weights: Any | None = None,
    coordinate_weight: float = 0.0,
    smooth_pairs: Any | None = None,
    smooth_weight: float = 0.0,
    anchor: str = "rigid",
    init: Any | None = None,
    max_iter: int = 300,
    tol: float = 1e-6,
) -> tuple[np.ndarray, int, float]:
    """Metric SMACOF for an explicit sparse set of unordered node pairs.

    Missing pairs are deliberately absent from the objective. ``smooth_pairs``
    adds a graph-Laplacian penalty on differences between neighbouring
    displacement vectors.  This preserves local network coherence without
    allocating an all-pairs distance matrix or coupling temporal states.

    ``anchor`` selects the frame the geographic penalties are measured
    against:

    ``"rigid"`` (default)
        Anchor toward the reference coordinates as given. A uniform
        expansion or contraction of the whole network is penalised as
        heavily as any other displacement, so ``coordinate_weight`` resists
        overall growth.

    ``"similarity"``
        Anchor toward the best uniformly-scaled, recentred copy of the
        reference, with the scale re-estimated each iteration by Procrustes.
        Only *shape* distortion is penalised; growing or shrinking the map
        as a whole is free. This matters whenever the interesting signal is
        the change in overall scale between scenarios -- e.g. a transit
        network that inflates at night, or a road network that is near
        scale-proportional to geography so a rigid anchor would cancel the
        expansion instead of exhibiting it. ``smooth_pairs`` differences are
        likewise measured against the scaled reference.
    """
    reference = np.asarray(reference_coordinates, dtype=float)
    pair_array = np.asarray(pairs, dtype=int)
    target = np.asarray(dissimilarities, dtype=float)
    if reference.shape != (n_nodes, 2):
        raise ValueError("reference_coordinates must have shape (n_nodes, 2)")
    if pair_array.ndim != 2 or pair_array.shape[1] != 2 or len(pair_array) == 0:
        raise ValueError("pairs must have shape (n_pairs, 2) and be non-empty")
    if (
        target.shape != (len(pair_array),)
        or not np.isfinite(target).all()
        or np.any(target <= 0)
    ):
        raise ValueError("dissimilarities must be finite positive values per pair")
    if (
        np.any(pair_array < 0)
        or np.any(pair_array >= n_nodes)
        or np.any(pair_array[:, 0] == pair_array[:, 1])
    ):
        raise ValueError("pairs must reference distinct valid node indices")
    w = (
        np.ones(len(pair_array), dtype=float)
        if weights is None
        else np.asarray(weights, dtype=float)
    )
    if w.shape != (len(pair_array),) or not np.isfinite(w).all() or np.any(w <= 0):
        raise ValueError("weights must be finite positive values per pair")
    if not np.isfinite(coordinate_weight) or coordinate_weight < 0:
        raise ValueError("coordinate_weight must be finite and non-negative")
    if not np.isfinite(smooth_weight) or smooth_weight < 0:
        raise ValueError("smooth_weight must be finite and non-negative")
    if anchor not in {"rigid", "similarity"}:
        raise ValueError("anchor must be one of {'rigid', 'similarity'}")
    x = reference.copy() if init is None else np.asarray(init, dtype=float).copy()
    if x.shape != reference.shape:
        raise ValueError("init must have shape (n_nodes, 2)")
    i, j = pair_array.T
    rows = np.concatenate([i, j, i, j])
    cols = np.concatenate([i, j, j, i])
    data = np.concatenate([w, w, -w, -w])
    laplacian = coo_matrix((data, (rows, cols)), shape=(n_nodes, n_nodes)).tocsr()
    smooth_laplacian = coo_matrix((n_nodes, n_nodes), dtype=float).tocsr()
    if smooth_weight > 0:
        smooth = np.asarray(smooth_pairs, dtype=int)
        if smooth.ndim != 2 or smooth.shape[1] != 2 or len(smooth) == 0:
            raise ValueError(
                "smooth_pairs must have shape (n_smooth_pairs, 2) when "
                "smooth_weight is positive"
            )
        if (
            np.any(smooth < 0)
            or np.any(smooth >= n_nodes)
            or np.any(smooth[:, 0] == smooth[:, 1])
        ):
            raise ValueError("smooth_pairs must reference distinct valid nodes")
        smooth_i, smooth_j = smooth.T
        smooth_rows = np.concatenate([smooth_i, smooth_j, smooth_i, smooth_j])
        smooth_cols = np.concatenate([smooth_i, smooth_j, smooth_j, smooth_i])
        smooth_data = np.concatenate(
            [
                np.ones(len(smooth)),
                np.ones(len(smooth)),
                -np.ones(len(smooth)),
                -np.ones(len(smooth)),
            ]
        )
        smooth_laplacian = coo_matrix(
            (smooth_data, (smooth_rows, smooth_cols)),
            shape=(n_nodes, n_nodes),
        ).tocsr()
    # A tiny ridge makes disconnected observation components well-defined.
    system = (
        laplacian
        + smooth_weight * smooth_laplacian
        + coo_matrix(
            (
                np.full(n_nodes, coordinate_weight + 1e-10),
                (np.arange(n_nodes), np.arange(n_nodes)),
            ),
            shape=(n_nodes, n_nodes),
        ).tocsr()
    )
    solver = splu(system.tocsc())

    # The geographic penalties (anchor + displacement smoothing) both pull
    # toward a baseline copy of the reference. Only the linear ``constant``
    # of the normal equations depends on that baseline; the system matrix,
    # and therefore its factorisation, do not -- so "similarity" costs one
    # cheap Procrustes scale per iteration and nothing more.
    reference_centered = reference - reference.mean(axis=0)
    reference_sq = float(np.sum(reference_centered * reference_centered))

    def anchor_baseline(current: np.ndarray) -> np.ndarray:
        if anchor == "rigid":
            return reference
        centered = current - current.mean(axis=0)
        scale = (
            float(np.sum(centered * reference_centered)) / reference_sq
            if reference_sq > 0
            else 1.0
        )
        return scale * reference_centered + current.mean(axis=0)

    def anchor_constant(baseline: np.ndarray) -> np.ndarray:
        value = coordinate_weight * baseline
        if smooth_weight > 0:
            value = value + smooth_weight * (smooth_laplacian @ baseline)
        return value

    constant = anchor_constant(reference)
    previous = np.inf
    for iteration in range(1, max_iter + 1):
        if anchor == "similarity":
            constant = anchor_constant(anchor_baseline(x))
        delta = x[i] - x[j]
        distance = np.linalg.norm(delta, axis=1)
        ratio = np.divide(
            w * target, distance, out=np.zeros_like(target), where=distance > 1e-12
        )
        b_rows = np.concatenate([i, j, i, j])
        b_cols = np.concatenate([i, j, j, i])
        b_data = np.concatenate([ratio, ratio, -ratio, -ratio])
        b = coo_matrix((b_data, (b_rows, b_cols)), shape=(n_nodes, n_nodes)).tocsr()
        updated = np.column_stack(
            [solver.solve(b @ x[:, axis] + constant[:, axis]) for axis in range(2)]
        )
        residual = np.linalg.norm(updated[i] - updated[j], axis=1) - target
        stress = float(np.sum(w * residual**2))
        if abs(previous - stress) / max(previous, 1e-12) <= tol:
            return updated, iteration, stress
        x, previous = updated, stress
    return x, max_iter, float(previous)
