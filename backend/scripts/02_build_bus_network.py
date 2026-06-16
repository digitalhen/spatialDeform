#!/usr/bin/env python3
"""Build the static bus-network graph from a raw GeoJSON of stops + segments.

Reads a node/edge GeoJSON (TfL bus export from step 01, or the bootstrap street
network) and writes `data/interim/bus-network.json` in the graph-first schema:
nodes (id/lat/lon/name) and edges (id/source/target/length_m/geometry/routes).
"""

from __future__ import annotations

import _bootstrap  # noqa: F401
import argparse
from pathlib import Path

from cartogram import config
from cartogram.geo import polyline_length_m
from cartogram.io import read_json, write_json
from cartogram.osm_project import project_to_osm_streets


def node_id(props: dict, index: int) -> str:
    nid = props.get("node_id", props.get("osmid"))
    return str(nid) if nid is not None else f"n{index}"


def edge_id(props: dict, index: int) -> str:
    if props.get("id") is not None:
        return str(props["id"])
    if props.get("u") is not None and props.get("v") is not None:
        return f"{props['u']}-{props['v']}"
    return f"e{index}"


def routes_of(props: dict) -> list[str]:
    lines = props.get("lines") or props.get("routes")
    if isinstance(lines, list):
        return [str(x) for x in lines]
    return []


def main() -> None:
    parser = argparse.ArgumentParser(description="Build interim bus-network graph.")
    parser.add_argument("--city", default=config.DEFAULT_CITY)
    parser.add_argument("--source", type=Path, default=None,
                        help="Raw node/edge GeoJSON. Defaults to fetched TfL data, "
                             "falling back to the bootstrap street network.")
    args = parser.parse_args()

    source = args.source
    if source is None:
        fetched = config.RAW / f"{args.city}-bus-raw" / f"{args.city}-bus.geojson"
        source = fetched if fetched.exists() else config.BOOTSTRAP_GEOJSON
    geo = read_json(source)
    print(f"source: {source}")

    nodes = []
    node_ids = set()
    for i, f in enumerate(geo["features"]):
        p = f["properties"]
        if p.get("feature_type") == "node" and f["geometry"]["type"] == "Point":
            lon, lat = f["geometry"]["coordinates"]
            nid = node_id(p, i)
            node_ids.add(nid)
            node = {"id": nid, "lat": lat, "lon": lon, "type": "bus_stop"}
            if p.get("name"):
                node["name"] = p["name"]
            nodes.append(node)

    edges = []
    for i, f in enumerate(geo["features"]):
        p = f["properties"]
        if p.get("feature_type") == "edge" and f["geometry"]["type"] == "LineString":
            coords = f["geometry"]["coordinates"]
            u = str(p["u"]) if p.get("u") is not None else None
            v = str(p["v"]) if p.get("v") is not None else None
            if u not in node_ids or v not in node_ids:
                continue
            length = p.get("length")
            if not isinstance(length, (int, float)) or length <= 0:
                length = polyline_length_m(coords)
            edges.append({
                "id": edge_id(p, i),
                "source": u,
                "target": v,
                "length_m": round(float(length), 1),
                "geometry": coords,
                "routes": routes_of(p),
            })

    if config.PROJECT_BUS_TO_OSM:
        print("projecting bus stops and edges onto OSM street graph")
        nodes, edges, stats = project_to_osm_streets(nodes, edges, args.city)
        print({"osm_projection": stats}, flush=True)

    payload = {"version": "0.1", "city": args.city, "crs": "EPSG:4326",
               "nodes": nodes, "edges": edges}
    out = write_json(config.INTERIM / config.BUS_NETWORK, payload)
    print(f"wrote {out}: {len(nodes)} nodes, {len(edges)} edges")


if __name__ == "__main__":
    main()
