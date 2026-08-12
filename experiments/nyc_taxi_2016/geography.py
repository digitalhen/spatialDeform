"""Cached OSM Manhattan boundary and full drive-network reference."""

from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import networkx as nx

from .config import ExperimentConfig, ensure_directories
from .manifest import record_artifact


def _osmnx():
    try:
        import osmnx as ox
    except ImportError as exc:  # pragma: no cover - dependency-group guard
        raise ImportError(
            "Install the experiment group: uv sync --group experiment"
        ) from exc
    return ox


def acquire_manhattan_boundary(
    config: ExperimentConfig, *, overwrite: bool = False
) -> Path:
    """Geocode and freeze the OSM administrative polygon used by every stage."""
    ensure_directories(config)
    destination = config.boundary_file
    if destination.is_file() and not overwrite:
        return destination
    ox = _osmnx()
    cache_folder = config.data_dir / "osm" / "request_cache"
    cache_folder.mkdir(parents=True, exist_ok=True)
    ox.settings.use_cache = True
    ox.settings.cache_folder = str(cache_folder)
    boundary = ox.geocoder.geocode_to_gdf(config.osm_place_query)
    boundary = boundary.loc[boundary.geometry.notna(), ["display_name", "geometry"]]
    if boundary.empty:
        raise ValueError(f"OSM returned no boundary for {config.osm_place_query!r}")
    boundary = boundary.to_crs("EPSG:4326")
    destination.parent.mkdir(parents=True, exist_ok=True)
    boundary.to_file(destination, driver="GeoJSON")
    record_artifact(
        config.manifest_file,
        name="osm_manhattan_boundary",
        path=destination,
        metadata={"place_query": config.osm_place_query, "crs": "EPSG:4326"},
    )
    return destination


def load_manhattan_boundary(config: ExperimentConfig) -> gpd.GeoDataFrame:
    """Load the frozen OSM polygon, acquiring it only when absent."""
    path = acquire_manhattan_boundary(config)
    boundary = gpd.read_file(path).to_crs("EPSG:4326")
    if boundary.empty or boundary.geometry.is_empty.any():
        raise ValueError("Cached Manhattan boundary is empty")
    return boundary


def manhattan_polygon(config: ExperimentConfig):
    """Return the shared WGS84 polygon used for graph and trip filtering."""
    boundary = load_manhattan_boundary(config)
    return (
        boundary.geometry.union_all()
        if hasattr(boundary.geometry, "union_all")
        else boundary.geometry.unary_union
    )


def acquire_osm_graph(config: ExperimentConfig, *, overwrite: bool = False) -> Path:
    """Acquire, project, simplify and freeze the complete Manhattan drive graph."""
    ensure_directories(config)
    destination = config.osm_graph_file
    if destination.is_file() and not overwrite:
        return destination
    ox = _osmnx()
    cache_folder = config.data_dir / "osm" / "request_cache"
    cache_folder.mkdir(parents=True, exist_ok=True)
    ox.settings.use_cache = True
    ox.settings.cache_folder = str(cache_folder)
    graph_options = {"network_type": config.osm_network_type}
    if config.highway_filter:
        graph_options["custom_filter"] = config.highway_filter
    graph = ox.graph.graph_from_polygon(manhattan_polygon(config), **graph_options)
    undirected = ox.convert.to_undirected(graph)
    largest_nodes = max(nx.connected_components(undirected), key=len)
    reference = undirected.subgraph(largest_nodes).copy()
    projected = ox.projection.project_graph(reference)
    destination.parent.mkdir(parents=True, exist_ok=True)
    ox.io.save_graphml(projected, filepath=destination)
    record_artifact(
        config.manifest_file,
        name="osm_manhattan_drive_graph",
        path=destination,
        metadata={
            "boundary_sha256": record_artifact(
                config.manifest_file,
                name="osm_manhattan_boundary",
                path=config.boundary_file,
                metadata={"place_query": config.osm_place_query},
            )["sha256"],
            "network_type": config.osm_network_type,
            "highway_filter": config.highway_filter or None,
            "largest_component_nodes": len(projected),
            "crs": str(projected.graph.get("crs")),
        },
    )
    return destination


def load_osm_reference(
    config: ExperimentConfig,
) -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame]:
    """Return stable projected node and edge tables from the frozen GraphML."""
    if not config.osm_graph_file.is_file():
        acquire_osm_graph(config)
    ox = _osmnx()
    graph = ox.io.load_graphml(config.osm_graph_file)
    nodes, edges = ox.convert.graph_to_gdfs(graph, nodes=True, edges=True)
    nodes = nodes.reset_index().rename(columns={"osmid": "node_id"})
    edges = edges.reset_index().rename(columns={"u": "source", "v": "target"})
    if "node_id" not in nodes.columns:
        nodes = nodes.rename(columns={nodes.columns[0]: "node_id"})
    for column in ("source", "target", "length"):
        if column not in edges.columns:
            raise ValueError(f"Frozen OSM graph is missing {column!r}")
    return nodes.sort_values("node_id").reset_index(drop=True), edges.reset_index(
        drop=True
    )
