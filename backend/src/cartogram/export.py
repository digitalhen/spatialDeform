"""Assemble the frontend-first cartogram JSON."""

from __future__ import annotations

import numpy as np

from .schemas import BusNetwork, Cartogram, OutEdge, OutNode, Timeframe


def build_cartogram(
    net: BusNetwork,
    timeframes: list[Timeframe],
    layouts: dict[str, np.ndarray],  # tf_id -> (n, 2) normalised positions
    congestion: dict[str, np.ndarray],  # tf_id -> (e,) 0..1, in net edge order
    anchor_ids: set[str],
) -> Cartogram:
    tf_ids = [tf["id"] for tf in timeframes]

    out_nodes: list[OutNode] = []
    for i, nd in enumerate(net["nodes"]):
        out_nodes.append({
            "id": nd["id"],
            "name": nd.get("name"),
            "lat": nd["lat"],
            "lon": nd["lon"],
            "anchor": nd["id"] in anchor_ids,
            "layouts": {
                tf: [round(float(layouts[tf][i, 0]), 5), round(float(layouts[tf][i, 1]), 5)]
                for tf in tf_ids
            },
        })

    out_edges: list[OutEdge] = []
    for j, e in enumerate(net["edges"]):
        geom = e.get("geometry")
        if not geom:
            geom = [[e["source_lon"], e["source_lat"]], [e["target_lon"], e["target_lat"]]]  # type: ignore
        out_edges.append({
            "id": e["id"],
            "source": e["source"],
            "target": e["target"],
            "routes": e.get("routes", []),
            "geometry": geom,
            "congestion": {tf: round(float(congestion[tf][j]), 4) for tf in tf_ids},
        })

    return {
        "version": "0.1",
        "city": net.get("city", "unknown"),
        "timeframes": [{"id": tf["id"], "label": tf.get("label", tf["id"])} for tf in timeframes],
        "nodes": out_nodes,
        "edges": out_edges,
    }
