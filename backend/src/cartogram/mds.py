"""Geographically-regularised, temporally-smoothed MDS (SMACOF).

Minimises, per timeframe h:

    L(X) =  sum_{i<j} w_ij ( ||X_i - X_j|| - s * T_ij )^2     (travel-time stress)
          + sum_i geo_coef_i * ||X_i - G_i||^2                (geographic anchor)
          + smooth_coef * sum_i ||X_i - X^(h-1)_i||^2         (temporal smoothness)

via SMACOF majorisation. Each iteration solves the Guttman transform with the
quadratic penalties folded into one symmetric positive-definite system, so the
geographic anchor also fixes the absolute frame (no Procrustes needed).
"""

from __future__ import annotations

import numpy as np
from scipy.linalg import cho_factor, cho_solve

from .geo import pairwise_dist


def fit_scale(d_target: np.ndarray, d_geo: np.ndarray, w: np.ndarray) -> float:
    """Least-squares scale s minimising sum w (d_geo - s*d_target)^2."""
    num = float((w * d_geo * d_target).sum())
    den = float((w * d_target ** 2).sum())
    return num / den if den > 0 else 1.0


def geo_coefficients(
    importance: np.ndarray,
    is_anchor: np.ndarray,
    lam_geo: float,
    anchor_boost: float,
    n: int,
    total_w: float,
) -> np.ndarray:
    """Per-node geographic anchor weights, normalised by P/n so lam_geo is
    interpretable in roughly [0, 1]; anchor stops are boosted."""
    factor = total_w / n if n else 0.0
    coef = factor * lam_geo * importance
    return np.where(is_anchor, coef * anchor_boost, coef)


def smacof(
    delta: np.ndarray,
    w: np.ndarray,
    geo: np.ndarray,
    x_prev: np.ndarray | None,
    geo_coef: np.ndarray,
    smooth_coef: float,
    x_init: np.ndarray,
    iters: int,
) -> np.ndarray:
    n = delta.shape[0]
    w = w.copy()
    np.fill_diagonal(w, 0.0)

    v = np.diag(w.sum(axis=1)) - w
    diag_add = geo_coef + (smooth_coef if x_prev is not None else 0.0)
    m = v + np.diag(diag_add)
    cho = cho_factor(m)

    rhs_const = geo_coef[:, None] * geo
    if x_prev is not None and smooth_coef > 0:
        rhs_const = rhs_const + smooth_coef * x_prev

    x = x_init.copy()
    eye = np.diag_indices(n)
    for _ in range(iters):
        dx = pairwise_dist(x)
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = np.where(dx > 1e-9, w * delta / dx, 0.0)
        b = -ratio
        b[eye] = ratio.sum(axis=1)
        x = cho_solve(cho, b @ x + rhs_const)
    return x


def landmark_embed(
    d_ll: np.ndarray,
    geo_l: np.ndarray,
    x_prev_l: np.ndarray | None,
    geo_coef_l: np.ndarray,
    smooth_coef: float,
    s: float,
    x_init: np.ndarray,
    iters: int,
) -> np.ndarray:
    """Embed the L landmark stops exactly via dense regularised SMACOF."""
    L = d_ll.shape[0]
    w = np.ones((L, L))
    return smacof(s * d_ll, w, geo_l, x_prev_l, geo_coef_l, smooth_coef, x_init, iters)


def place_nodes(
    delta_nl: np.ndarray,      # (n, L) target distances node->landmark (s * travel time)
    geo: np.ndarray,           # (n, 2)
    x_prev: np.ndarray | None,
    geo_coef: np.ndarray,      # (n,)
    smooth_coef: float,
    landmark_pos: np.ndarray,  # (L, 2) fixed
    landmark_idx: np.ndarray,
    x_init: np.ndarray,
    iters: int,
) -> np.ndarray:
    """Place every node against the fixed landmark positions by per-node SMACOF
    (each node is independent given the landmarks), with the geographic and
    temporal penalties folded in. Vectorised over all nodes -> scales linearly.
    """
    n, L = delta_nl.shape
    y = landmark_pos.astype(np.float32)
    delta = delta_nl.astype(np.float32)
    geo32 = geo.astype(np.float32)

    denom = np.full(n, float(L), dtype=np.float32) + geo_coef.astype(np.float32)
    base = geo_coef.astype(np.float32)[:, None] * geo32
    if x_prev is not None and smooth_coef > 0:
        denom = denom + np.float32(smooth_coef)
        base = base + np.float32(smooth_coef) * x_prev.astype(np.float32)

    y_sum = y.sum(axis=0)[None, :]
    x = x_init.astype(np.float32).copy()
    for _ in range(iters):
        diff = x[:, None, :] - y[None, :, :]            # (n, L, 2)
        dist = np.sqrt(np.maximum((diff ** 2).sum(-1), 1e-12))  # (n, L)
        ratio = delta / dist                             # (n, L)
        term = y_sum + (ratio[..., None] * diff).sum(axis=1)  # (n, 2)
        x = (term + base) / denom[:, None]
        x[landmark_idx] = y
    return x


def normalize_layouts(layouts: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Normalise every timeframe into a shared 0..1 box (preserving relative
    size between timeframes) with y flipped for screen space."""
    allpts = np.vstack(list(layouts.values()))
    mn = allpts.min(axis=0)
    mx = allpts.max(axis=0)
    span = max(float(mx[0] - mn[0]), float(mx[1] - mn[1])) or 1.0
    out: dict[str, np.ndarray] = {}
    for tf, p in layouts.items():
        nx = (p[:, 0] - mn[0]) / span
        ny = (mx[1] - p[:, 1]) / span  # flip y
        out[tf] = np.column_stack([nx, ny])
    return out
