"""TfL rail topology, timetable, and current segment-status processing."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone

from .config import TIMEFRAME_HOURS
from .geo import polyline_length_m
from .timetable import accumulate, to_hourly

RAIL_MODES = ("tube", "overground", "dlr", "elizabeth-line")

# TfL severity 10 is good service. Lower values represent progressively more
# disruptive states. Closures/suspensions are availability states, not delays.
SEVERITY_MULTIPLIER: dict[int, float | None] = {
    10: 1.0,
    9: 1.15,
    8: 1.25,
    7: 1.35,
    6: 1.50,
    5: None,
    4: None,
    3: None,
    2: None,
    1: None,
    0: None,
}

MODE_FALLBACK_SPEED_MPS = {
    "tube": 12.0,
    "overground": 16.0,
    "dlr": 10.0,
    "elizabeth-line": 22.0,
}


def build_rail_network(
    city: str,
    lines: Sequence[dict],
    sequences: Mapping[tuple[str, str], dict],
) -> tuple[dict, list[dict]]:
    """Build a graph-first rail network from TfL route-sequence responses."""
    line_mode = {str(line["id"]): str(line.get("modeName") or "rail") for line in lines}
    line_name = {str(line["id"]): str(line.get("name") or line["id"]) for line in lines}
    stops: dict[str, dict] = {}
    edges: dict[tuple[str, str], dict] = {}
    routes: list[dict] = []

    for (line_id, direction), document in sequences.items():
        mode = line_mode.get(line_id, "rail")
        for sequence in (document or {}).get("stopPointSequences", []):
            stop_ids: list[str] = []
            for stop in sequence.get("stopPoint", []):
                stop_id = stop.get("id") or stop.get("naptanId")
                lat = stop.get("lat")
                lon = stop.get("lon")
                if not stop_id or lat is None or lon is None:
                    continue
                stop_id = str(stop_id)
                current = stops.setdefault(
                    stop_id,
                    {
                        "id": stop_id,
                        "name": stop.get("name") or stop.get("commonName") or stop_id,
                        "lat": float(lat),
                        "lon": float(lon),
                        "type": "rail_station",
                        "lines": set(),
                        "modes": set(),
                    },
                )
                current["lines"].add(line_id)
                current["modes"].add(mode)
                stop_ids.append(stop_id)
            if len(stop_ids) < 2:
                continue
            routes.append(
                {
                    "line": line_id,
                    "line_name": line_name.get(line_id, line_id),
                    "mode": mode,
                    "direction": direction,
                    "branch_id": sequence.get("branchId"),
                    "stops": stop_ids,
                }
            )
            for source, target in zip(stop_ids[:-1], stop_ids[1:]):
                if source == target:
                    continue
                edge = edges.setdefault(
                    (source, target),
                    {"lines": set(), "modes": set()},
                )
                edge["lines"].add(line_id)
                edge["modes"].add(mode)

    nodes_out = []
    for stop_id in sorted(stops):
        stop = stops[stop_id]
        nodes_out.append(
            {
                **{
                    key: value
                    for key, value in stop.items()
                    if key not in {"lines", "modes"}
                },
                "lines": sorted(stop["lines"]),
                "modes": sorted(stop["modes"]),
            }
        )

    edges_out = []
    for (source, target), data in sorted(edges.items()):
        a = stops[source]
        b = stops[target]
        geometry = [[a["lon"], a["lat"]], [b["lon"], b["lat"]]]
        modes = sorted(data["modes"])
        edges_out.append(
            {
                "id": f"{source}-{target}",
                "source": source,
                "target": target,
                "length_m": round(polyline_length_m(geometry), 1),
                "geometry": geometry,
                "routes": sorted(data["lines"]),
                "mode": modes[0] if len(modes) == 1 else "rail",
                "modes": modes,
            }
        )

    return (
        {
            "version": "0.2",
            "city": city,
            "crs": "EPSG:4326",
            "modes": list(RAIL_MODES),
            "nodes": nodes_out,
            "edges": edges_out,
        },
        routes,
    )


def build_segment_delay_document(
    city: str,
    network: dict,
    routes: Sequence[dict],
    timetable_documents: Sequence[dict],
    statuses_by_line: Mapping[str, Sequence[dict]],
    *,
    captured_at: str | None = None,
) -> dict:
    """Create complete scheduled and current-status delay data for each edge."""
    captured_at = captured_at or datetime.now(timezone.utc).isoformat()
    accumulator: dict[tuple[str, int], list[float]] = {}
    for document in timetable_documents:
        accumulate(document, accumulator)
    hourly = to_hourly(accumulator, city)
    edge_times, free_times, coverage = complete_edge_times(network, hourly)

    edge_delays: dict[str, dict[str, float]] = {}
    congestion: dict[str, dict[str, float]] = {}
    all_ratios: list[float] = []
    for timeframe in hourly["timeframes"]:
        timeframe_id = timeframe["id"]
        edge_delays[timeframe_id] = {}
        congestion[timeframe_id] = {}
        for edge in network["edges"]:
            edge_id = edge["id"]
            scheduled = edge_times[timeframe_id][edge_id]
            free = free_times[edge_id]
            delay = max(0.0, scheduled - free)
            edge_delays[timeframe_id][edge_id] = round(delay, 1)
            all_ratios.append(scheduled / free if free > 0 else 1.0)

    normalizer = max(percentile(all_ratios, 95) - 1.0, 1e-6)
    for timeframe in hourly["timeframes"]:
        timeframe_id = timeframe["id"]
        for edge in network["edges"]:
            edge_id = edge["id"]
            ratio = edge_times[timeframe_id][edge_id] / free_times[edge_id]
            congestion[timeframe_id][edge_id] = round(
                max(0.0, min(1.0, (ratio - 1.0) / normalizer)), 4
            )

    line_status = summarize_line_statuses(statuses_by_line)
    segment_status = map_statuses_to_segments(
        network,
        routes,
        line_status,
        edge_times,
        captured_at=captured_at,
    )
    return {
        "version": "0.2",
        "city": city,
        "unit": "seconds",
        "generated_at": captured_at,
        "source": {
            "topology": "TfL Unified API Line Route Sequence",
            "scheduled_times": "TfL Unified API Line Timetable",
            "current_status": "TfL Unified API Line Status",
            "current_segment_delay_method": "status-severity estimate; not measured running time",
        },
        "timeframes": hourly["timeframes"],
        "edge_times": edge_times,
        "free_times": free_times,
        "edge_delays": edge_delays,
        "congestion": congestion,
        "coverage": coverage,
        "line_status": line_status,
        "segment_status": segment_status,
    }


def complete_edge_times(network: dict, hourly: dict) -> tuple[dict, dict, dict]:
    """Fill every timeframe for every segment, retaining source coverage."""
    timeframe_ids = [str(tf["id"]) for tf in hourly["timeframes"]]
    source_times = hourly.get("edge_times", {})
    completed = {timeframe_id: {} for timeframe_id in timeframe_ids}
    free_times: dict[str, float] = {}
    observed_segments = 0
    observed_cells = 0
    total_cells = len(network["edges"]) * len(timeframe_ids)

    for edge in network["edges"]:
        edge_id = edge["id"]
        observed = [
            float(source_times.get(tf, {}).get(edge_id))
            for tf in timeframe_ids
            if source_times.get(tf, {}).get(edge_id) is not None
        ]
        if observed:
            base = max(min(observed), 5.0)
            observed_segments += 1
        else:
            modes = edge.get("modes") or [edge.get("mode", "tube")]
            speed = max(MODE_FALLBACK_SPEED_MPS.get(str(mode), 12.0) for mode in modes)
            base = max(float(edge.get("length_m", 0.0)) / speed, 5.0)
        free_times[edge_id] = round(base, 1)
        for timeframe_id in timeframe_ids:
            value = source_times.get(timeframe_id, {}).get(edge_id)
            if value is not None:
                observed_cells += 1
            completed[timeframe_id][edge_id] = round(max(float(value or base), 5.0), 1)

    return (
        completed,
        free_times,
        {
            "segments_total": len(network["edges"]),
            "segments_with_timetable": observed_segments,
            "timetable_segment_fraction": round(
                observed_segments / max(len(network["edges"]), 1), 4
            ),
            "timeframe_cells_total": total_cells,
            "timeframe_cells_observed": observed_cells,
            "timetable_cell_fraction": round(observed_cells / max(total_cells, 1), 4),
        },
    )


def summarize_line_statuses(
    statuses_by_line: Mapping[str, Sequence[dict]],
) -> dict[str, dict]:
    summaries: dict[str, dict] = {}
    for line_id, documents in statuses_by_line.items():
        statuses = [
            status
            for document in documents
            for status in document.get("lineStatuses", [])
        ]
        if statuses:
            worst = min(
                statuses, key=lambda status: int(status.get("statusSeverity", 10))
            )
            severity = int(worst.get("statusSeverity", 10))
            summaries[line_id] = {
                "severity": severity,
                "description": worst.get("statusSeverityDescription") or "Unknown",
                "reason": worst.get("reason"),
                "category": (worst.get("disruption") or {}).get("category"),
                "delay_multiplier": SEVERITY_MULTIPLIER.get(severity),
                "available": SEVERITY_MULTIPLIER.get(severity) is not None,
            }
        else:
            summaries[line_id] = {
                "severity": 10,
                "description": "Good Service",
                "reason": None,
                "category": None,
                "delay_multiplier": 1.0,
                "available": True,
            }
    return summaries


def map_statuses_to_segments(
    network: dict,
    routes: Sequence[dict],
    line_status: Mapping[str, dict],
    edge_times: Mapping[str, Mapping[str, float]],
    *,
    captured_at: str,
) -> dict[str, dict]:
    """Map line status text onto route spans and estimate segment impact."""
    node_names = {
        str(node["id"]): str(node.get("name") or node["id"])
        for node in network["nodes"]
    }
    edge_by_id = {str(edge["id"]): edge for edge in network["edges"]}
    result = {
        edge_id: {
            "severity": 10,
            "description": "Good Service",
            "reason": None,
            "available": True,
            "delay_multiplier": 1.0,
            "estimated_delay_seconds": 0.0,
            "affected_lines": [],
            "source": "tfl_line_status",
            "estimate": True,
        }
        for edge_id in edge_by_id
    }
    captured_hour = _captured_hour(captured_at)
    current_timeframe = (
        f"{min(TIMEFRAME_HOURS, key=lambda hour: abs(hour - captured_hour)):02d}"
    )

    routes_by_line: dict[str, list[dict]] = {}
    for route in routes:
        routes_by_line.setdefault(str(route["line"]), []).append(route)

    for line_id, status in line_status.items():
        severity = int(status.get("severity", 10))
        if severity >= 10:
            continue
        affected = affected_edge_ids(
            routes_by_line.get(line_id, []),
            node_names,
            str(status.get("reason") or ""),
        )
        if not affected:
            affected = {
                str(edge["id"])
                for edge in network["edges"]
                if line_id in edge.get("routes", [])
            }
        for edge_id in affected:
            if edge_id not in result or line_id not in edge_by_id[edge_id].get(
                "routes", []
            ):
                continue
            existing = result[edge_id]
            if line_id not in existing["affected_lines"]:
                existing["affected_lines"].append(line_id)
            if severity > int(existing["severity"]):
                continue
            multiplier = status.get("delay_multiplier")
            scheduled = float(edge_times.get(current_timeframe, {}).get(edge_id, 0.0))
            existing.update(
                {
                    "severity": severity,
                    "description": status.get("description"),
                    "reason": status.get("reason"),
                    "available": bool(status.get("available", True)),
                    "delay_multiplier": multiplier,
                    "estimated_delay_seconds": (
                        round(scheduled * (float(multiplier) - 1.0), 1)
                        if multiplier is not None
                        else None
                    ),
                }
            )
    for status in result.values():
        status["affected_lines"].sort()
    return result


def affected_edge_ids(
    routes: Sequence[dict],
    node_names: Mapping[str, str],
    reason: str,
) -> set[str]:
    """Infer affected route spans from station names mentioned in status text."""
    if not reason:
        return set()
    primary = re.split(
        r"replacement bus|tickets are being accepted", reason, flags=re.I
    )[0]
    normalized_reason = normalize_name(primary)
    adjacency: dict[str, set[str]] = {}
    directed_edges: set[tuple[str, str]] = set()
    line_stops: set[str] = set()
    for route in routes:
        stops = [str(stop) for stop in route.get("stops", [])]
        line_stops.update(stops)
        for source, target in zip(stops[:-1], stops[1:]):
            adjacency.setdefault(source, set()).add(target)
            adjacency.setdefault(target, set()).add(source)
            directed_edges.add((source, target))

    mentions: list[tuple[int, str]] = []
    for stop_id in line_stops:
        name = normalize_name(node_names.get(stop_id, stop_id))
        if len(name) < 4:
            continue
        position = normalized_reason.find(name)
        if position < 0 and name.startswith("heathrow "):
            position = normalized_reason.find("heathrow")
        if position >= 0:
            mentions.append((position, stop_id))
    mentions.sort()
    mentioned_stops = list(dict.fromkeys(stop_id for _, stop_id in mentions))
    if len(mentioned_stops) < 2:
        return set()

    origin = mentioned_stops[0]
    affected: set[str] = set()
    for destination in mentioned_stops[1:]:
        path = shortest_unweighted_path(adjacency, origin, destination)
        for source, target in zip(path[:-1], path[1:]):
            if (source, target) in directed_edges:
                affected.add(f"{source}-{target}")
            if (target, source) in directed_edges:
                affected.add(f"{target}-{source}")
    return affected


def shortest_unweighted_path(
    adjacency: Mapping[str, set[str]], source: str, target: str
) -> list[str]:
    if source == target:
        return [source]
    queue = [source]
    parent: dict[str, str | None] = {source: None}
    for node in queue:
        for neighbor in adjacency.get(node, set()):
            if neighbor in parent:
                continue
            parent[neighbor] = node
            if neighbor == target:
                path = [target]
                while parent[path[-1]] is not None:
                    path.append(str(parent[path[-1]]))
                return list(reversed(path))
            queue.append(neighbor)
    return []


def normalize_name(value: str) -> str:
    value = value.lower().replace("&", "and")
    value = re.sub(r"\b(underground|rail|dlr|station|international)\b", " ", value)
    return " ".join(re.findall(r"[a-z0-9]+", value))


def percentile(values: Sequence[float], percentage: float) -> float:
    if not values:
        return 1.0
    ordered = sorted(float(value) for value in values)
    position = (len(ordered) - 1) * percentage / 100.0
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = position - lower
    return ordered[lower] * (1.0 - fraction) + ordered[upper] * fraction


def _captured_hour(value: str) -> int:
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00")).hour
    except ValueError:
        return datetime.now(timezone.utc).hour
