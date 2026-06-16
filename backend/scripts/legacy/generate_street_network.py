#!/usr/bin/env python3
"""Generate simplified, density-subsampled street network GeoJSON for UK cities."""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path

import networkx as nx
import osmnx as ox
from shapely import LineString

ox.settings.log_console = True
ox.settings.use_cache = True

CITIES: dict[str, dict[str, object]] = {
    "london": {"name": "Soho, London", "center": (51.5136, -0.1365), "radius_m": 700},
    "liverpool": {"name": "Liverpool City Centre", "center": (53.4070, -2.9916), "radius_m": 800},
    "edinburgh": {"name": "Edinburgh Old Town", "center": (55.9496, -3.1908), "radius_m": 700},
    "manchester": {"name": "Manchester Northern Quarter", "center": (53.4836, -2.2358), "radius_m": 650},
}

DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parents[1] / "frontend" / "public" / "data"
TIME_STEPS = [
    {"t": "06:00", "label": "Dawn", "peak": 0.10},
    {"t": "08:00", "label": "Morning Rush", "peak": 1.00},
    {"t": "10:00", "label": "Mid-morning", "peak": 0.45},
    {"t": "12:00", "label": "Midday", "peak": 0.55},
    {"t": "14:00", "label": "Early Afternoon", "peak": 0.40},
    {"t": "16:00", "label": "Afternoon", "peak": 0.70},
    {"t": "18:00", "label": "Evening Rush", "peak": 0.95},
]


def download_drive_network(center: tuple[float, float], radius_m: int) -> nx.MultiDiGraph:
    return ox.graph_from_point(center, dist=radius_m, network_type="drive", simplify=False)


def simplify_network(G: nx.MultiDiGraph) -> nx.MultiDiGraph:
    G = ox.simplification.simplify_graph(
        G,
        node_attrs_include=None,
        edge_attrs_differ=None,
        remove_rings=True,
        track_merged=False,
        edge_attr_aggs=None,
    )
    return ox.truncate.largest_component(G)


def line_coordinates(geometry: LineString) -> list[list[float]]:
    return [[float(x), float(y)] for x, y in geometry.coords]


def point_coordinates(geometry) -> list[float]:
    return [float(geometry.x), float(geometry.y)]


def edge_id(u: int, v: int, key: int, duplicate_counts: dict[str, int]) -> str:
    base_id = f"{u}-{v}"
    return base_id if duplicate_counts[base_id] == 1 else f"{base_id}-{key}"


def build_network_geojson(G: nx.MultiDiGraph) -> tuple[dict, list[dict]]:
    nodes_gdf, edges_gdf = ox.graph_to_gdfs(G, nodes=True, edges=True)

    if nodes_gdf.crs is not None and nodes_gdf.crs.to_epsg() != 4326:
        nodes_gdf = nodes_gdf.to_crs(epsg=4326)
        edges_gdf = edges_gdf.to_crs(epsg=4326)

    features = []
    for osmid, row in nodes_gdf.iterrows():
        features.append(
            {
                "type": "Feature",
                "geometry": {"type": "Point", "coordinates": point_coordinates(row.geometry)},
                "properties": {"feature_type": "node", "osmid": str(osmid)},
            }
        )

    duplicate_counts = Counter(f"{u}-{v}" for u, v, _ in edges_gdf.index)

    edge_records = []
    for (u, v, key), row in edges_gdf.iterrows():
        edge_key = edge_id(u, v, key, duplicate_counts)
        edge = {
            "id": edge_key,
            "has_explicit_id": duplicate_counts[f"{u}-{v}"] > 1,
            "u": str(u),
            "v": str(v),
            "length": float(row["length"]),
            "geometry": row.geometry,
        }
        edge_records.append(edge)
        properties = {
            "feature_type": "edge",
            "u": edge["u"],
            "v": edge["v"],
            "length": round(edge["length"], 3),
        }
        if edge["has_explicit_id"]:
            properties["id"] = edge["id"]

        features.append(
            {
                "type": "Feature",
                "geometry": {"type": "LineString", "coordinates": line_coordinates(row.geometry)},
                "properties": properties,
            }
        )

    return {"type": "FeatureCollection", "features": features}, edge_records


def build_timeseries(city: str, edge_records: list[dict]) -> dict:
    rng = random.Random(city)
    steps = []
    edge_profiles = {
        edge["id"]: {"base": rng.uniform(0.05, 0.35), "sensitivity": rng.uniform(0.35, 0.75)}
        for edge in edge_records
    }

    for step in TIME_STEPS:
        raw_values = {}
        for edge in edge_records:
            profile = edge_profiles[edge["id"]]
            noise = rng.uniform(-0.08, 0.08)
            raw_values[edge["id"]] = profile["base"] + step["peak"] * profile["sensitivity"] + noise

        min_value = min(raw_values.values())
        max_value = max(raw_values.values())
        span = max_value - min_value or 1
        edges = {
            edge_id: round((value - min_value) / span, 3)
            for edge_id, value in raw_values.items()
        }

        steps.append({"t": step["t"], "label": step["label"], "edges": edges})

    return {"city": city, "steps": steps}


def write_city_files(G: nx.MultiDiGraph, city: str, output_dir: Path) -> tuple[Path, Path]:
    network_geojson, edge_records = build_network_geojson(G)
    timeseries = build_timeseries(city, edge_records)

    output_dir.mkdir(parents=True, exist_ok=True)
    geojson_path = output_dir / f"{city}.geojson"
    timeseries_path = output_dir / f"{city}.timeseries.json"
    geojson_path.write_text(json.dumps(network_geojson, separators=(",", ":")), encoding="utf-8")
    timeseries_path.write_text(json.dumps(timeseries, separators=(",", ":")), encoding="utf-8")
    return geojson_path, timeseries_path


def process_city(name: str, config: dict[str, object], output_dir: Path) -> tuple[Path, Path]:
    print(f"\n=== {name} ({config['name']}) ===")

    print("Downloading drive network...")
    G = download_drive_network(config["center"], config["radius_m"])
    print(f"  Raw graph: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")

    print("Simplifying graph...")
    G = simplify_network(G)
    print(f"  Simplified graph: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")

    print(f"Writing frontend data files for {name}...")
    return write_city_files(G, name, output_dir)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate street network GeoJSON for UK cities.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory for output GeoJSON files.",
    )
    parser.add_argument(
        "--cities",
        nargs="*",
        choices=list(CITIES.keys()),
        default=list(CITIES.keys()),
        help="Cities to process (default: all).",
    )
    args = parser.parse_args()

    for name in args.cities:
        process_city(name, CITIES[name], args.output_dir)

    print("\nDone.")


if __name__ == "__main__":
    main()
