#!/usr/bin/env python3
"""Generate delay-state metadata and an OSMnx street reference layer."""

from __future__ import annotations

import _bootstrap  # noqa: F401
import argparse
from pathlib import Path
from typing import Any

import pandas as pd

from cartogram import config
from cartogram.delay_states import build_temporal_buckets, state_for_hour
from cartogram.io import read_json, write_json


def _edge_geometry(graph: Any, u: Any, v: Any, data: dict[str, Any]) -> list[list[float]]:
    geom = data.get("geometry")
    if geom is not None:
        return [[round(float(x), 7), round(float(y), 7)] for x, y in geom.coords]
    return [
        [round(float(graph.nodes[u]["x"]), 7), round(float(graph.nodes[u]["y"]), 7)],
        [round(float(graph.nodes[v]["x"]), 7), round(float(graph.nodes[v]["y"]), 7)],
    ]


def load_osm_streets(graphml: Path, max_edges: int) -> dict[str, Any]:
    import osmnx as ox

    graph = ox.io.load_graphml(graphml)
    streets = []
    for i, (u, v, data) in enumerate(graph.edges(data=True)):
        if i >= max_edges:
            break
        highway = data.get("highway")
        if isinstance(highway, list):
            highway = highway[0] if highway else None
        streets.append({
            "id": str(data.get("osmid", f"{u}-{v}-{i}")),
            "geometry": _edge_geometry(graph, u, v, data),
            "highway": str(highway or "road"),
        })
    return {
        "crs": str(graph.graph.get("crs", "EPSG:4326")),
        "edge_count": graph.number_of_edges(),
        "rendered_edge_count": len(streets),
        "edges": streets,
    }


def build_timeframes(trend_csv: Path) -> list[dict[str, Any]]:
    trend = pd.read_csv(trend_csv)
    out = []
    for row in trend.sort_values("hour_num").itertuples(index=False):
        state = state_for_hour(str(row.hour), float(row.mean_delay_minutes))
        out.append({
            "id": str(row.hour).zfill(2),
            "label": row.label,
            "timestamp": state["timestamp"],
            "raw_average_delay": state["raw_average_delay"],
            "delay_bucket": state["delay_bucket"],
            "visual_intensity": state["visual_intensity"],
            "bucket_id": state["bucket_id"],
            "display_label": state["display_label"],
            "timestamp_range": state["timestamp_range"],
            "animation_order": state["animation_order"],
            "median_delay": round(float(row.median_delay_minutes), 6),
            "p90_delay": round(float(row.p90_delay_minutes), 6),
            "station_count": int(row.station_count),
        })
    return out


def build_station_points(station_csv: Path, net: dict[str, Any]) -> list[dict[str, Any]]:
    station_delay = pd.read_csv(station_csv)
    delay_by_station: dict[str, dict[str, float]] = {}
    for row in station_delay.itertuples(index=False):
        delay_by_station.setdefault(str(row.station_id), {})[str(row.hour).zfill(2)] = round(
            float(row.delay_minutes),
            6,
        )

    points = []
    for node in net["nodes"]:
        station_id = str(node["id"])
        delays = delay_by_station.get(station_id)
        if not delays:
            continue
        points.append({
            "id": station_id,
            "name": node.get("name") or station_id,
            "geometry": [round(float(node["lon"]), 7), round(float(node["lat"]), 7)],
            "crs": "EPSG:4326",
            "delay_minutes": delays,
        })
    return points


def build_bus_edges(net: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        {
            "id": edge["id"],
            "source": edge["source"],
            "target": edge["target"],
            "geometry": edge.get("geometry", []),
            "crs": "EPSG:4326",
            "routes": edge.get("routes", []),
        }
        for edge in net["edges"]
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate processed delay-state dataset.")
    parser.add_argument("--city", default=config.DEFAULT_CITY)
    parser.add_argument("--max-street-edges", type=int, default=45000)
    parser.add_argument("--trend", type=Path, default=config.PROCESSED / "overall-delay-trend.csv")
    parser.add_argument("--station-delay", type=Path, default=config.PROCESSED / "station-delay-by-hour.csv")
    parser.add_argument("--network", type=Path, default=config.INTERIM / config.BUS_NETWORK)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    graphml = config.RAW / f"{args.city}-bus-raw" / config.OSM_GRAPHML
    if not graphml.exists():
        raise SystemExit(f"missing {graphml}; run step 02 with OSM projection first")

    net = read_json(args.network)
    timeframes = build_timeframes(args.trend)
    delay_by_hour = {
        str(tf["id"]).zfill(2): float(tf["raw_average_delay"]) for tf in timeframes
    }
    payload = {
        "version": "0.1",
        "city": args.city,
        "spatial_reference": {
            "source": "OSMnx",
            "crs": "EPSG:4326",
            "osm_graph": str(graphml),
            "note": "Bus stops, bus edge geometry, station delay points, and street geometry are all lon/lat from the OSMnx street graph reference.",
        },
        "timeframes": timeframes,
        "temporal_buckets": build_temporal_buckets(delay_by_hour),
        "street_map": load_osm_streets(graphml, args.max_street_edges),
        "bus_edges": build_bus_edges(net),
        "station_points": build_station_points(args.station_delay, net),
    }

    out = args.out or (config.PROCESSED / f"{args.city}-delay-states.json")
    written = write_json(out, payload)
    print(f"wrote {written}")
    print({
        "timeframes": len(timeframes),
        "street_edges": len(payload["street_map"]["edges"]),
        "bus_edges": len(payload["bus_edges"]),
        "station_points": len(payload["station_points"]),
    })


if __name__ == "__main__":
    main()
