"""Station-level delay summaries derived from hourly edge travel times."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

from .schemas import BusNetwork, HourlyEdgeTimes


@dataclass(frozen=True)
class StationDelayRow:
    station_id: str
    station_name: str
    hour: str
    label: str
    delay_seconds: float
    delay_minutes: float
    incident_edges: int


def station_delay_rows(net: BusNetwork, hourly: HourlyEdgeTimes) -> list[StationDelayRow]:
    """Average incident-edge delay per station and timeframe.

    Edge delay is measured against each edge's fastest observed travel time
    across the available timeframes. A station's hourly delay is the mean delay
    of all timed edges touching that station.
    """
    timeframes = hourly["timeframes"]
    tf_ids = [tf["id"] for tf in timeframes]
    labels = {tf["id"]: tf["label"] for tf in timeframes}
    edge_times = hourly["edge_times"]

    edge_ids = {edge["id"] for edge in net["edges"]}
    free_flow: dict[str, float] = {}
    for edge_id in edge_ids:
        values = [
            float(edge_times.get(tf_id, {}).get(edge_id))
            for tf_id in tf_ids
            if edge_times.get(tf_id, {}).get(edge_id) is not None
        ]
        if values:
            free_flow[edge_id] = min(values)

    station_names = {node["id"]: node.get("name") or node["id"] for node in net["nodes"]}
    incident: dict[str, list[str]] = defaultdict(list)
    for edge in net["edges"]:
        edge_id = edge["id"]
        if edge_id not in free_flow:
            continue
        incident[edge["source"]].append(edge_id)
        incident[edge["target"]].append(edge_id)

    rows: list[StationDelayRow] = []
    for station_id in sorted(incident):
        edge_ids_for_station = incident[station_id]
        for tf_id in tf_ids:
            delays = []
            frame_times = edge_times.get(tf_id, {})
            for edge_id in edge_ids_for_station:
                observed = frame_times.get(edge_id)
                if observed is None:
                    continue
                delays.append(max(float(observed) - free_flow[edge_id], 0.0))
            if not delays:
                continue
            delay_seconds = sum(delays) / len(delays)
            rows.append(
                StationDelayRow(
                    station_id=station_id,
                    station_name=station_names.get(station_id, station_id),
                    hour=tf_id,
                    label=labels.get(tf_id, tf_id),
                    delay_seconds=delay_seconds,
                    delay_minutes=delay_seconds / 60.0,
                    incident_edges=len(delays),
                )
            )
    return rows


def top_station_ids(rows: list[StationDelayRow], limit: int, rank_by: str = "mean") -> list[str]:
    """Return station ids ranked by mean or peak delay."""
    grouped: dict[str, list[StationDelayRow]] = defaultdict(list)
    for row in rows:
        grouped[row.station_id].append(row)

    def score(item: tuple[str, list[StationDelayRow]]) -> float:
        values = [row.delay_minutes for row in item[1]]
        if rank_by == "peak":
            return max(values)
        return sum(values) / len(values)

    return [station_id for station_id, _ in sorted(grouped.items(), key=score, reverse=True)[:limit]]
