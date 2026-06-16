"""Landmark/anchor sampling: pick pivot stops for landmark MDS."""

from __future__ import annotations

import numpy as np

from .graph import degree
from .schemas import BusNetwork


def sample_landmarks(net: BusNetwork, n_landmarks: int, n_anchors: int):
    """Pick well-spread, well-connected pivot stops via farthest-point sampling
    (vectorised, scales to ~20k stops). Returns landmark ids, the anchor subset
    (the most central/spread, pinned hard to geography), and a per-node
    importance in [0, 1] (normalised degree).
    """
    nodes = net["nodes"]
    n = len(nodes)
    if n == 0:
        return [], [], {}

    deg = degree(net)
    importance = deg / deg.max() if deg.max() > 0 else np.ones(n)

    ll = np.array([[float(nd["lon"]), float(nd["lat"])] for nd in nodes], dtype=float)
    ll[:, 0] *= np.cos(np.radians(ll[:, 1].mean()))  # proportional longitude

    k = min(n_landmarks, n)
    start = int(np.argmax(deg))
    chosen = [start]
    mind = np.hypot(ll[:, 0] - ll[start, 0], ll[:, 1] - ll[start, 1])
    for _ in range(k - 1):
        score = mind * (0.5 + importance)  # favour spread + central hubs
        score[chosen] = -1.0
        nxt = int(np.argmax(score))
        chosen.append(nxt)
        d = np.hypot(ll[:, 0] - ll[nxt, 0], ll[:, 1] - ll[nxt, 1])
        mind = np.minimum(mind, d)

    landmark_ids = [nodes[i]["id"] for i in chosen]
    anchor_ids = landmark_ids[: min(n_anchors, k)]
    importance_map = {nodes[i]["id"]: round(float(importance[i]), 4) for i in range(n)}
    return landmark_ids, anchor_ids, importance_map
