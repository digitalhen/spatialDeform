"""Project bus stops and stop-to-stop edges onto an OSMnx street graph."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import networkx as nx

from . import config
from .geo import haversine_m, polyline_length_m
from .schemas import Edge, Node


def project_to_osm_streets(
    nodes: list[Node],
    edges: list[Edge],
    city: str,
) -> tuple[list[Node], list[Edge], dict[str, int]]:
    """Snap bus stops to OSM street nodes and route edges along OSM streets.

    The raw TfL topology provides consecutive stop pairs, but its edge geometry
    is a straight chord between stops. This replaces those chords with shortest
    paths over an OSMnx street graph where the path is plausible; otherwise it
    falls back to a straight line between snapped stops.
    """
    if not nodes or not edges:
        return nodes, edges, {"routed": 0, "fallback": 0, "osm_nodes": 0}

    ox = _import_osmnx()
    graph_path = config.RAW / f"{city}-bus-raw" / config.OSM_GRAPHML
    graph_path.parent.mkdir(parents=True, exist_ok=True)
    graph = _load_or_download_graph(ox, graph_path, nodes)
    graph_u = _to_undirected(ox, graph)

    node_by_id = {str(n["id"]): n for n in nodes}
    xs = [float(n["lon"]) for n in nodes]
    ys = [float(n["lat"]) for n in nodes]
    nearest, dists = ox.distance.nearest_nodes(graph, X=xs, Y=ys, return_dist=True)
    if not isinstance(nearest, list):
        nearest = list(nearest)
    if not isinstance(dists, list):
        dists = list(dists)

    snapped_nodes: list[Node] = []
    osm_node_by_bus_id: dict[str, Any] = {}
    dropped_stops = 0
    for nd, osm_id, snap_dist in zip(nodes, nearest, dists):
        if float(snap_dist) > config.OSM_MAX_SNAP_M:
            dropped_stops += 1
            continue
        data = graph.nodes[osm_id]
        osm_node_by_bus_id[str(nd["id"])] = osm_id
        snapped = dict(nd)
        snapped["original_lat"] = float(nd["lat"])  # type: ignore[typeddict-unknown-key]
        snapped["original_lon"] = float(nd["lon"])  # type: ignore[typeddict-unknown-key]
        snapped["lat"] = float(data["y"])
        snapped["lon"] = float(data["x"])
        snapped["osm_node"] = str(osm_id)  # type: ignore[typeddict-unknown-key]
        snapped["osm_snap_m"] = round(float(snap_dist), 1)  # type: ignore[typeddict-unknown-key]
        snapped_nodes.append(snapped)

    node_by_id = {str(n["id"]): n for n in snapped_nodes}
    routed = 0
    fallback = 0
    dropped_edges = 0
    same_osm_node_edges = 0
    zero_length_edges = 0
    route_cache: dict[tuple[Any, Any], tuple[list[list[float]] | None, float]] = {}
    street_edges: list[Edge] = []
    for edge_num, edge in enumerate(edges, 1):
        source = str(edge["source"])
        target = str(edge["target"])
        u = osm_node_by_bus_id.get(source)
        v = osm_node_by_bus_id.get(target)
        source_node = node_by_id.get(source)
        target_node = node_by_id.get(target)
        if u is None or v is None or source_node is None or target_node is None:
            dropped_edges += 1
            continue
        if u == v:
            same_osm_node_edges += 1

        straight = haversine_m(
            float(source_node["lon"]),
            float(source_node["lat"]),
            float(target_node["lon"]),
            float(target_node["lat"]),
        )
        cache_key = (u, v)
        cached = route_cache.get(cache_key)
        if cached is None:
            coords = _route_coords(graph_u, u, v)
            length = polyline_length_m(coords) if coords else 0.0
            route_cache[cache_key] = (coords, length)
        else:
            coords, length = cached

        if coords:
            max_len = straight * config.OSM_ROUTE_MAX_FACTOR + config.OSM_ROUTE_MAX_EXTRA_M
            if length <= max_len:
                routed += 1
            else:
                coords = None

        if not coords:
            fallback += 1
            coords = _fallback_edge_coords(graph, u, v, source_node, target_node)
            length = polyline_length_m(coords)
        if length < 1.0:
            zero_length_edges += 1
            coords = _original_edge_coords(source_node, target_node)
            length = polyline_length_m(coords)

        updated = dict(edge)
        updated["geometry"] = coords
        updated["length_m"] = round(float(length), 1)
        updated["osm_projected"] = True  # type: ignore[typeddict-unknown-key]
        street_edges.append(updated)
        if edge_num % 1000 == 0:
            print(
                {
                    "osm_routed_edges": edge_num,
                    "kept": len(street_edges),
                    "routed": routed,
                    "fallback": fallback,
                    "dropped_edges": dropped_edges,
                },
                flush=True,
            )

    return snapped_nodes, street_edges, {
        "routed": routed,
        "fallback": fallback,
        "dropped_stops": dropped_stops,
        "dropped_edges": dropped_edges,
        "same_osm_node_edges": same_osm_node_edges,
        "zero_length_edges": zero_length_edges,
        "osm_nodes": graph.number_of_nodes(),
        "osm_edges": graph.number_of_edges(),
    }


def _import_osmnx():
    try:
        import osmnx as ox
    except ImportError as exc:
        raise SystemExit(
            "OSM street projection requires osmnx. Run `uv sync` in backend."
        ) from exc
    return ox


def _load_or_download_graph(ox, graph_path: Path, nodes: list[Node]):
    if graph_path.exists():
        return ox.io.load_graphml(graph_path)

    ox.settings.use_cache = True
    ox.settings.cache_folder = str(graph_path.parent / "osmnx-cache")
    ox.settings.requests_timeout = 300

    if config.OSM_PLACE_QUERY:
        graph = ox.graph.graph_from_place(
            config.OSM_PLACE_QUERY,
            network_type=config.OSM_NETWORK_TYPE,
            simplify=True,
            retain_all=False,
            truncate_by_edge=True,
        )
    else:
        left = min(float(n["lon"]) for n in nodes) - config.OSM_BBOX_PAD_DEG
        right = max(float(n["lon"]) for n in nodes) + config.OSM_BBOX_PAD_DEG
        bottom = min(float(n["lat"]) for n in nodes) - config.OSM_BBOX_PAD_DEG
        top = max(float(n["lat"]) for n in nodes) + config.OSM_BBOX_PAD_DEG
        bbox = (left, bottom, right, top)
        graph = ox.graph.graph_from_bbox(
            bbox,
            network_type=config.OSM_NETWORK_TYPE,
            simplify=True,
            retain_all=False,
            truncate_by_edge=True,
        )
    ox.io.save_graphml(graph, graph_path)
    return graph


def _to_undirected(ox, graph):
    if hasattr(ox, "convert") and hasattr(ox.convert, "to_undirected"):
        return ox.convert.to_undirected(graph)
    return graph.to_undirected()


def _route_coords(graph, source, target) -> list[list[float]] | None:
    if source == target:
        return None
    try:
        route = nx.shortest_path(graph, source, target, weight="length")
    except (nx.NetworkXNoPath, nx.NodeNotFound):
        return None

    coords: list[list[float]] = []
    for a, b in zip(route[:-1], route[1:]):
        segment = _edge_coords(graph, a, b)
        if not segment:
            segment = [
                [float(graph.nodes[a]["x"]), float(graph.nodes[a]["y"])],
                [float(graph.nodes[b]["x"]), float(graph.nodes[b]["y"])],
            ]
        if coords and segment and coords[-1] == segment[0]:
            coords.extend(segment[1:])
        else:
            coords.extend(segment)
    return coords or None


def _fallback_edge_coords(graph, source, target, source_node: Node, target_node: Node) -> list[list[float]]:
    if source == target:
        return _original_edge_coords(source_node, target_node)
    a = graph.nodes[source]
    b = graph.nodes[target]
    return [[float(a["x"]), float(a["y"])], [float(b["x"]), float(b["y"])]]


def _original_edge_coords(source_node: Node, target_node: Node) -> list[list[float]]:
    return [
        [
            float(source_node.get("original_lon", source_node["lon"])),
            float(source_node.get("original_lat", source_node["lat"])),
        ],
        [
            float(target_node.get("original_lon", target_node["lon"])),
            float(target_node.get("original_lat", target_node["lat"])),
        ],
    ]


def _edge_coords(graph, u, v) -> list[list[float]] | None:
    data = graph.get_edge_data(u, v)
    if not data:
        return None
    if isinstance(data, dict) and "geometry" in data:
        best = data
    else:
        best = min(data.values(), key=lambda d: float(d.get("length", 0.0) or 0.0))
    geom = best.get("geometry")
    if geom is None:
        return None
    coords = [[float(x), float(y)] for x, y in geom.coords]
    if coords:
        ux = float(graph.nodes[u]["x"])
        uy = float(graph.nodes[u]["y"])
        vx = float(graph.nodes[v]["x"])
        vy = float(graph.nodes[v]["y"])
        start_u = (coords[0][0] - ux) ** 2 + (coords[0][1] - uy) ** 2
        start_v = (coords[0][0] - vx) ** 2 + (coords[0][1] - vy) ** 2
        if start_v < start_u:
            coords.reverse()
    return coords
