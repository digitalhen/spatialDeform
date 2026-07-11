"""Generic graph-distance warping built on landmark MDS.

The functions here are intentionally independent of buses, TfL, or OSM. Given
node coordinates, graph distances to landmarks for each state, and a free-flow
distance reference, they return one 2D layout per state where visual distance is
proportional to the supplied graph distance.
"""

from __future__ import annotations

from dataclasses import dataclass
from collections.abc import Mapping, Sequence

import numpy as np

from .graph import landmark_distances
from .mds import fit_scale, landmark_embed, place_nodes


@dataclass(frozen=True)
class LandmarkWarpConfig:
    lam_geo: float
    lam_smooth: float
    anchor_boost: float
    landmark_iters: int
    node_iters: int


def graph_distance_matrices(
    n: int,
    edges_ab: Sequence[tuple[int, int]],
    weights_by_state: Mapping[str, np.ndarray],
    landmark_idx: np.ndarray,
) -> dict[str, np.ndarray]:
    """Compute node-to-landmark shortest-path distances for each state."""
    return {
        state: landmark_distances(n, edges_ab, weights, landmark_idx).astype(np.float32)
        for state, weights in weights_by_state.items()
    }


def landmark_distance_warp_layouts(
    geo: np.ndarray,
    distances_by_state: Mapping[str, np.ndarray],
    free_distances: np.ndarray,
    landmark_idx: np.ndarray,
    config: LandmarkWarpConfig,
    state_order: Sequence[str] | None = None,
    importance: np.ndarray | None = None,
    is_anchor: np.ndarray | None = None,
) -> tuple[dict[str, np.ndarray], float]:
    """Fit one landmark-MDS layout per graph-distance state.

    Parameters are generic arrays:
    - `geo`: node coordinates in a metric 2D space, shape `(n, 2)`
    - `distances_by_state`: state id -> node-to-landmark graph distances `(n, L)`
    - `free_distances`: node-to-landmark reference distances `(n, L)`
    - `landmark_idx`: landmark node indices into `geo`

    Returns `(layouts, scale)` where `scale` converts graph-distance units into
    coordinate units and is shared by every state.
    """
    n = geo.shape[0]
    landmark_idx = np.asarray(landmark_idx, dtype=int)
    L = len(landmark_idx)
    if n == 0 or L == 0:
        return {}, 1.0

    order = list(state_order or distances_by_state.keys())
    importance = np.ones(n, dtype=float) if importance is None else np.asarray(importance, dtype=float)
    is_anchor = np.zeros(n, dtype=bool) if is_anchor is None else np.asarray(is_anchor, dtype=bool)

    geo_l = geo[landmark_idx]
    geo_dl = np.sqrt(((geo[:, None, :] - geo_l[None, :, :]) ** 2).sum(-1))
    scale = fit_scale(free_distances, geo_dl, np.ones_like(free_distances))

    node_geo_coef = config.lam_geo * L * importance
    node_geo_coef = np.where(is_anchor, node_geo_coef * config.anchor_boost, node_geo_coef)
    node_smooth = config.lam_smooth * L

    imp_l = importance[landmark_idx]
    anc_l = is_anchor[landmark_idx]
    factor_l = (L - 1) / 2.0
    geo_coef_l = factor_l * config.lam_geo * imp_l
    geo_coef_l = np.where(anc_l, geo_coef_l * config.anchor_boost, geo_coef_l)
    smooth_l = factor_l * config.lam_smooth

    layouts: dict[str, np.ndarray] = {}
    x_prev = None
    yl_prev = None
    for state in order:
        d_nl = distances_by_state[state]
        d_ll = d_nl[landmark_idx]
        yl = landmark_embed(
            d_ll,
            geo_l,
            yl_prev,
            geo_coef_l,
            smooth_l,
            scale,
            x_init=yl_prev if yl_prev is not None else geo_l,
            iters=config.landmark_iters,
        )
        x = place_nodes(
            scale * d_nl,
            geo,
            x_prev,
            node_geo_coef,
            node_smooth,
            yl,
            landmark_idx,
            x_init=x_prev if x_prev is not None else geo,
            iters=config.node_iters,
        )
        layouts[state] = np.asarray(x, dtype=float)
        x_prev = x
        yl_prev = yl

    return layouts, scale
