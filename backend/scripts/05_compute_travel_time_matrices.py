#!/usr/bin/env python3
"""Compute node->landmark travel-time matrices per timeframe (landmark MDS).

For each timeframe, runs L-source Dijkstra to get every stop's travel time to
each landmark (n x L, not n x n, so it scales to ~20k stops). Caches the stack
plus a free-flow matrix to `data/interim/travel-time-matrices.npz`.
"""

from __future__ import annotations

import _bootstrap  # noqa: F401
import argparse

import numpy as np

from cartogram import config
from cartogram.graph import edge_endpoints, landmark_distances, node_index
from cartogram.io import read_json
from cartogram.travel_times import time_arrays


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute node->landmark matrices.")
    parser.add_argument("--city", default=config.DEFAULT_CITY)
    args = parser.parse_args()

    net = read_json(config.INTERIM / config.BUS_NETWORK)
    hourly = read_json(config.INTERIM / config.HOURLY_EDGE_TIMES)
    anchors = read_json(config.INTERIM / config.ANCHORS)

    n = len(net["nodes"])
    idx = node_index(net)
    landmark_idx = np.array([idx[i] for i in anchors["landmarks"] if i in idx])
    pairs, kept = edge_endpoints(net)
    kept_edges = [net["edges"][i] for i in kept]

    tf_ids, times, free = time_arrays(kept_edges, hourly)
    labels = {tf["id"]: tf.get("label", tf["id"]) for tf in hourly["timeframes"]}

    free_mat = landmark_distances(n, pairs, free, landmark_idx).astype(np.float32)
    mats = np.stack([
        landmark_distances(n, pairs, times[tf], landmark_idx).astype(np.float32)
        for tf in tf_ids
    ])
    print(f"{args.city}: {n} nodes, {len(landmark_idx)} landmarks, "
          f"{len(tf_ids)} timeframes, matrices {mats.shape}")

    np.savez_compressed(
        config.INTERIM / config.MATRICES,
        mats=mats, free=free_mat,
        landmark_idx=landmark_idx,
        tf_ids=np.array(tf_ids), tf_labels=np.array([labels[t] for t in tf_ids]),
        node_ids=np.array([str(x["id"]) for x in net["nodes"]]),
    )
    print(f"wrote {config.INTERIM / config.MATRICES}")


if __name__ == "__main__":
    main()
