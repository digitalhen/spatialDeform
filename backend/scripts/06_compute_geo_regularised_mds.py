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
from cartogram.mds import fit_scale, landmark_embed, normalize_layouts, place_nodes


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

    # Per-node geo weights, scaled by L so lam_geo is ~[0,1] against L landmark
    # stress terms; anchors are boosted. Smoothness likewise scaled by L.
    node_geo_coef = args.lam_geo * L * importance
    node_geo_coef = np.where(is_anchor, node_geo_coef * args.anchor_boost, node_geo_coef)
    node_smooth = args.lam_smooth * L

    # Scale s: fit free-flow node->landmark times to geographic node->landmark
    # distances, shared across timeframes so a slower hour grows. Computed
    # directly as (n, L) to avoid an n x n pairwise matrix at ~20k stops.
    geo_l_pts = geo[landmark_idx]
    geo_dl = np.sqrt(((geo[:, None, :] - geo_l_pts[None, :, :]) ** 2).sum(-1))
    s = fit_scale(free_mat, geo_dl, np.ones_like(free_mat))
    print(f"{args.city}: n={n}, L={L}, scale s={s:.4f}, "
          f"lam_geo={args.lam_geo}, lam_smooth={args.lam_smooth}")

    # Landmark-only weights (dense subproblem).
    geo_l = geo[landmark_idx]
    imp_l = importance[landmark_idx]
    anc_l = is_anchor[landmark_idx]
    factor_l = (L - 1) / 2.0
    geo_coef_l = factor_l * args.lam_geo * imp_l
    geo_coef_l = np.where(anc_l, geo_coef_l * args.anchor_boost, geo_coef_l)
    smooth_l = factor_l * args.lam_smooth

    layouts: dict[str, np.ndarray] = {}
    x_prev = None
    yl_prev = None
    for k, tf in enumerate(tf_ids):
        d_nl = mats[k]                       # (n, L)
        d_ll = d_nl[landmark_idx]            # (L, L)
        yl = landmark_embed(d_ll, geo_l, yl_prev, geo_coef_l, smooth_l, s,
                            x_init=yl_prev if yl_prev is not None else geo_l, iters=args.iters)
        x = place_nodes(s * d_nl, geo, x_prev, node_geo_coef, node_smooth,
                        yl, landmark_idx, x_init=x_prev if x_prev is not None else geo,
                        iters=args.node_iters)
        move = float(np.linalg.norm(x - geo, axis=1).mean())
        print(f"  {tf}: mean displacement {move:.1f} m")
        layouts[tf] = np.asarray(x, dtype=float)
        x_prev = x
        yl_prev = yl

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
