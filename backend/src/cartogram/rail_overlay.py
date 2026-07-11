"""Attach a TfL rail network to the frontend cartogram document."""

from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree


def attach_rail_overlay(
    cartogram: dict,
    rail_network: dict,
    rail_delays: dict,
    *,
    baseline_timeframe: str = "14",
    neighbors: int = 8,
) -> dict:
    """Add rail stations/segments with bus-field-interpolated layout motion."""
    bus_nodes = list(cartogram.get("nodes", []))
    if not bus_nodes or not rail_network.get("nodes"):
        return cartogram
    timeframe_ids = [str(tf["id"]).zfill(2) for tf in cartogram["timeframes"]]
    if baseline_timeframe not in timeframe_ids:
        baseline_timeframe = timeframe_ids[0]

    mean_lat = sum(float(node["lat"]) for node in bus_nodes) / len(bus_nodes)
    cos_lat = np.cos(np.deg2rad(mean_lat)) or 1.0
    bus_geo = np.array(
        [[float(node["lon"]) * cos_lat, -float(node["lat"])] for node in bus_nodes]
    )
    bus_baseline = np.array(
        [node["layouts"][baseline_timeframe] for node in bus_nodes], dtype=float
    )
    affine_input = np.column_stack([bus_geo, np.ones(len(bus_geo))])
    affine, *_ = np.linalg.lstsq(affine_input, bus_baseline, rcond=None)

    rail_nodes = list(rail_network["nodes"])
    rail_geo = np.array(
        [[float(node["lon"]) * cos_lat, -float(node["lat"])] for node in rail_nodes]
    )
    rail_base = np.column_stack([rail_geo, np.ones(len(rail_geo))]) @ affine
    tree = cKDTree(bus_geo)
    k = min(max(1, neighbors), len(bus_geo))
    distances, indices = tree.query(rail_geo, k=k)
    if k == 1:
        distances = distances[:, None]
        indices = indices[:, None]
    weights = 1.0 / np.maximum(distances, 1e-9) ** 2
    weights /= weights.sum(axis=1, keepdims=True)

    rail_layouts: dict[str, np.ndarray] = {}
    for timeframe_id in timeframe_ids:
        bus_layout = np.array(
            [node["layouts"][timeframe_id] for node in bus_nodes], dtype=float
        )
        displacement = bus_layout - bus_baseline
        interpolated = np.einsum("ij,ijk->ik", weights, displacement[indices])
        rail_layouts[timeframe_id] = rail_base + interpolated

    for index, node in enumerate(rail_nodes):
        modes = list(node.get("modes", []))
        cartogram["nodes"].append(
            {
                "id": f"rail:{node['id']}",
                "name": node.get("name"),
                "lat": node["lat"],
                "lon": node["lon"],
                "anchor": False,
                "type": "rail_station",
                "mode": modes[0] if len(modes) == 1 else "rail",
                "modes": modes,
                "routes": list(node.get("lines", [])),
                "layouts": {
                    timeframe_id: [
                        round(float(rail_layouts[timeframe_id][index, 0]), 5),
                        round(float(rail_layouts[timeframe_id][index, 1]), 5),
                    ]
                    for timeframe_id in timeframe_ids
                },
            }
        )

    edge_times = rail_delays.get("edge_times", {})
    edge_delays = rail_delays.get("edge_delays", {})
    congestion = rail_delays.get("congestion", {})
    segment_status = rail_delays.get("segment_status", {})
    for edge in rail_network.get("edges", []):
        edge_id = str(edge["id"])
        modes = list(edge.get("modes", []))
        cartogram["edges"].append(
            {
                "id": f"rail:{edge_id}",
                "source": f"rail:{edge['source']}",
                "target": f"rail:{edge['target']}",
                "routes": list(edge.get("routes", [])),
                "geometry": edge.get("geometry", []),
                "mode": edge.get("mode", modes[0] if len(modes) == 1 else "rail"),
                "modes": modes,
                "congestion": {
                    timeframe_id: float(
                        congestion.get(timeframe_id, {}).get(edge_id, 0.0)
                    )
                    for timeframe_id in timeframe_ids
                },
                "travel_times": {
                    timeframe_id: float(
                        edge_times.get(timeframe_id, {}).get(edge_id, 0.0)
                    )
                    for timeframe_id in timeframe_ids
                },
                "scheduled_delay_seconds": {
                    timeframe_id: float(
                        edge_delays.get(timeframe_id, {}).get(edge_id, 0.0)
                    )
                    for timeframe_id in timeframe_ids
                },
                "current_status": segment_status.get(edge_id),
                "data_source": "tfl_rail",
            }
        )

    cartogram["version"] = "0.2"
    cartogram["network_summary"] = {
        "bus_nodes": len(bus_nodes),
        "rail_nodes": len(rail_nodes),
        "bus_edges": len(cartogram["edges"]) - len(rail_network.get("edges", [])),
        "rail_edges": len(rail_network.get("edges", [])),
        "rail_lines": len(rail_delays.get("line_status", {})),
    }
    cartogram["rail_snapshot"] = {
        "generated_at": rail_delays.get("generated_at"),
        "source": rail_delays.get("source"),
        "coverage": rail_delays.get("coverage"),
        "line_status": rail_delays.get("line_status", {}),
    }
    return cartogram
