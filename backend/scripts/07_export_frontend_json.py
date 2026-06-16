#!/usr/bin/env python3
"""Package the network, congestion, and MDS layouts into one frontend file.

Writes `data/processed/<city>-bus-cartogram.json` and copies it to
`frontend/public/data/<city>-bus-cartogram.json`, which the frontend loads
directly.
"""

from __future__ import annotations

import _bootstrap  # noqa: F401
import argparse

import numpy as np

from cartogram import config
from cartogram.export import build_cartogram
from cartogram.graph import edge_endpoints
from cartogram.io import read_json, write_json
from cartogram.travel_times import congestion as compute_congestion
from cartogram.travel_times import time_arrays


def attach_delay_states(carto: dict, city: str) -> dict:
    states_path = config.PROCESSED / f"{city}-delay-states.json"
    if not states_path.exists():
        return carto
    states = read_json(states_path)
    state_by_id = {str(tf["id"]).zfill(2): tf for tf in states.get("timeframes", [])}
    enriched = []
    for tf in carto["timeframes"]:
        state = state_by_id.get(str(tf["id"]).zfill(2), {})
        enriched.append({
            **tf,
            "timestamp": state.get("timestamp", tf.get("label", tf["id"])),
            "raw_average_delay": state.get("raw_average_delay", 0.0),
            "delay_bucket": state.get("delay_bucket", "daytime"),
            "visual_intensity": state.get("visual_intensity", 0.5),
            "bucket_id": state.get("bucket_id", state.get("delay_bucket", "daytime")),
            "display_label": state.get("display_label"),
            "timestamp_range": state.get("timestamp_range"),
            "animation_order": state.get("animation_order"),
        })
    carto["timeframes"] = enriched
    carto["temporal_buckets"] = states.get("temporal_buckets", [])
    carto["spatial_reference"] = states.get("spatial_reference")
    carto["street_map"] = states.get("street_map", {"crs": "EPSG:4326", "edges": []})
    return carto


def largest_component_node_indices(net: dict) -> list[int]:
    idx = {str(n["id"]): i for i, n in enumerate(net["nodes"])}
    adj = [set() for _ in net["nodes"]]
    for e in net["edges"]:
        a = idx.get(str(e["source"]))
        b = idx.get(str(e["target"]))
        if a is None or b is None:
            continue
        adj[a].add(b)
        adj[b].add(a)

    seen = [False] * len(adj)
    largest: list[int] = []
    for i in range(len(adj)):
        if seen[i]:
            continue
        stack = [i]
        seen[i] = True
        comp: list[int] = []
        while stack:
            u = stack.pop()
            comp.append(u)
            for v in adj[u]:
                if not seen[v]:
                    seen[v] = True
                    stack.append(v)
        if len(comp) > len(largest):
            largest = comp
    return sorted(largest)


def main() -> None:
    parser = argparse.ArgumentParser(description="Export frontend cartogram JSON.")
    parser.add_argument("--city", default=config.DEFAULT_CITY)
    args = parser.parse_args()

    net = read_json(config.INTERIM / config.BUS_NETWORK)
    net.setdefault("city", args.city)
    hourly = read_json(config.INTERIM / config.HOURLY_EDGE_TIMES)
    anchors = read_json(config.INTERIM / config.ANCHORS)
    layouts_doc = read_json(config.PROCESSED / config.city_layouts(args.city))

    # Keep only edges whose endpoints resolve (matches matrix/network ordering).
    pairs, kept = edge_endpoints(net)
    net = {**net, "edges": [net["edges"][i] for i in kept]}

    tf_ids, times, free = time_arrays(net["edges"], hourly)
    cong = compute_congestion(times, free)

    layouts = {tf: np.array(layouts_doc["layouts"][tf], dtype=float) for tf in tf_ids}
    timeframes = layouts_doc["timeframes"]

    # Remove visually broken joins from the render artifact. The source graph
    # still keeps these edges; this only prevents a few MDS outliers from
    # dominating the WebGL view with long rays.
    max_dist = float(config.MAX_RENDER_EDGE_LAYOUT_DIST)
    keep_render_edges = []
    dropped = []
    for i, (a, b) in enumerate(pairs):
        edge_max = max(float(np.linalg.norm(layouts[tf][a] - layouts[tf][b])) for tf in tf_ids)
        if edge_max <= max_dist:
            keep_render_edges.append(i)
        else:
            dropped.append((net["edges"][i]["id"], edge_max))
    if dropped:
        print(f"dropping {len(dropped)} render outlier edges "
              f"(layout distance > {max_dist:.3f})")
        net = {**net, "edges": [net["edges"][i] for i in keep_render_edges]}
        for tf in tf_ids:
            times[tf] = times[tf][keep_render_edges]
            cong[tf] = cong[tf][keep_render_edges]

    if config.KEEP_LARGEST_RENDER_COMPONENT:
        keep_nodes = largest_component_node_indices(net)
        if len(keep_nodes) < len(net["nodes"]):
            keep_ids = {net["nodes"][i]["id"] for i in keep_nodes}
            keep_edges = [
                i for i, e in enumerate(net["edges"])
                if e["source"] in keep_ids and e["target"] in keep_ids
            ]
            print(f"dropping {len(net['nodes']) - len(keep_nodes)} render nodes and "
                  f"{len(net['edges']) - len(keep_edges)} render edges outside "
                  "the largest component")
            net = {
                **net,
                "nodes": [net["nodes"][i] for i in keep_nodes],
                "edges": [net["edges"][i] for i in keep_edges],
            }
            for tf in tf_ids:
                layouts[tf] = layouts[tf][keep_nodes]
                times[tf] = times[tf][keep_edges]
                cong[tf] = cong[tf][keep_edges]

    carto = build_cartogram(
        net=net,
        timeframes=timeframes,
        layouts=layouts,
        congestion=cong,
        anchor_ids=set(anchors.get("anchors", [])),
    )
    carto = attach_delay_states(carto, args.city)

    processed = write_json(config.PROCESSED / config.city_cartogram(args.city), carto)
    frontend = write_json(config.FRONTEND_DATA / config.city_cartogram(args.city), carto)
    print(f"wrote {processed}")
    print(f"wrote {frontend} "
          f"({len(carto['nodes'])} nodes, {len(carto['edges'])} edges, "
          f"{len(carto['timeframes'])} timeframes)")


if __name__ == "__main__":
    main()
