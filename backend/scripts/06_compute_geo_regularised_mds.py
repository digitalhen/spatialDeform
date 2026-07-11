#!/usr/bin/env python3
"""Landmark MDS layouts (geographically regularised, temporally smoothed).

Embeds the landmark stops exactly via dense SMACOF, then places every stop
against those fixed landmarks (per-node, vectorised) so screen distance ~ travel
time. Anchored to geography (anchors pinned hard) and smoothed between
timeframes. Writes `data/processed/<city>-bus-layouts.json`.
"""

from __future__ import annotations

import _bootstrap  # noqa: F401
import argparse

import numpy as np

from cartogram import config
from cartogram.geo import geo_meters
from cartogram.graph import lonlat_array
from cartogram.io import read_json, write_json
from cartogram.mds import normalize_layouts
from cartogram.warp import LandmarkWarpConfig, landmark_distance_warp_layouts


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute landmark MDS layouts.")
    parser.add_argument("--city", default=config.DEFAULT_CITY)
    parser.add_argument("--lam-geo", type=float, default=config.LAM_GEO)
    parser.add_argument("--lam-smooth", type=float, default=config.LAM_SMOOTH)
    parser.add_argument("--anchor-boost", type=float, default=config.ANCHOR_BOOST)
    parser.add_argument("--iters", type=int, default=config.MDS_ITERS)
    parser.add_argument("--node-iters", type=int, default=config.NODE_ITERS)
    args = parser.parse_args()

    net = read_json(config.INTERIM / config.BUS_NETWORK)
    anchors = read_json(config.INTERIM / config.ANCHORS)
    cache = np.load(config.INTERIM / config.MATRICES, allow_pickle=False)

    tf_ids = [str(x) for x in cache["tf_ids"]]
    tf_labels = [str(x) for x in cache["tf_labels"]]
    mats = cache["mats"]                     # (T, n, L)
    free_mat = cache["free"]                 # (n, L)
    landmark_idx = cache["landmark_idx"].astype(int)
    node_ids_cache = [str(x) for x in cache["node_ids"]]

    net_node_ids = [str(n["id"]) for n in net["nodes"]]
    if net_node_ids != node_ids_cache:
        raise SystemExit("Node order mismatch with matrices; rerun step 05.")

    n = len(net["nodes"])
    L = len(landmark_idx)
    geo = geo_meters(lonlat_array(net))
    geo = geo - geo.mean(axis=0)

    importance = np.array([float(anchors["importance"].get(i, 1.0)) for i in net_node_ids])
    anchor_set = set(anchors.get("anchors", []))
    is_anchor = np.array([i in anchor_set for i in net_node_ids])

    warp_config = LandmarkWarpConfig(
        lam_geo=args.lam_geo,
        lam_smooth=args.lam_smooth,
        anchor_boost=args.anchor_boost,
        landmark_iters=args.iters,
        node_iters=args.node_iters,
    )
    distance_by_tf = {tf: mats[k] for k, tf in enumerate(tf_ids)}
    layouts, s = landmark_distance_warp_layouts(
        geo=geo,
        distances_by_state=distance_by_tf,
        free_distances=free_mat,
        landmark_idx=landmark_idx,
        config=warp_config,
        state_order=tf_ids,
        importance=importance,
        is_anchor=is_anchor,
    )
    print(f"{args.city}: n={n}, L={L}, scale s={s:.4f}, "
          f"lam_geo={args.lam_geo}, lam_smooth={args.lam_smooth}")

    for tf in tf_ids:
        move = float(np.linalg.norm(layouts[tf] - geo, axis=1).mean())
        print(f"  {tf}: mean displacement {move:.1f} m")

    norm = normalize_layouts(layouts)
    payload = {
        "version": "0.1", "city": args.city,
        "timeframes": [{"id": t, "label": lbl} for t, lbl in zip(tf_ids, tf_labels)],
        "node_ids": net_node_ids,
        "layouts": {tf: [[round(float(x), 5), round(float(y), 5)] for x, y in norm[tf]]
                    for tf in tf_ids},
    }
    out = write_json(config.PROCESSED / config.city_layouts(args.city), payload)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
