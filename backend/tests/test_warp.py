import numpy as np

from cartogram.geo import pairwise_dist
from cartogram.warp import LandmarkWarpConfig, landmark_distance_warp_layouts


def test_landmark_distance_warp_layouts_are_graph_domain_generic():
    geo = np.array([
        [-1.0, -1.0],
        [1.0, -1.0],
        [1.0, 1.0],
        [-1.0, 1.0],
    ])
    base = pairwise_dist(geo)
    landmark_idx = np.arange(len(geo))
    layouts, scale = landmark_distance_warp_layouts(
        geo=geo,
        distances_by_state={
            "low": 0.7 * base,
            "base": base,
            "high": 1.4 * base,
        },
        free_distances=base,
        landmark_idx=landmark_idx,
        config=LandmarkWarpConfig(
            lam_geo=0.01,
            lam_smooth=0.0,
            anchor_boost=1.0,
            landmark_iters=250,
            node_iters=20,
        ),
        state_order=["low", "base", "high"],
    )

    def radius(state: str) -> float:
        x = layouts[state]
        return float(np.linalg.norm(x - x.mean(axis=0), axis=1).mean())

    assert scale > 0
    assert radius("low") < radius("base")
    assert radius("high") > radius("base")
