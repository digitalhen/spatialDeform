#!/usr/bin/env python3
"""Validate rail source artifacts through the final multimodal frontend JSON."""

from __future__ import annotations

import _bootstrap  # noqa: F401
import argparse

from cartogram import config
from cartogram.io import read_json


def require(condition: bool, message: str) -> None:
    if not condition:
        raise SystemExit(f"multimodal validation failed: {message}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Validate multimodal pipeline artifacts."
    )
    parser.add_argument("--city", default=config.DEFAULT_CITY)
    args = parser.parse_args()

    rail = read_json(config.INTERIM / config.TRAIN_NETWORK)
    delays = read_json(config.INTERIM / config.TRAIN_SEGMENT_DELAYS)
    cartogram = read_json(config.FRONTEND_DATA / config.city_cartogram(args.city))

    station_ids = [str(node["id"]) for node in rail["nodes"]]
    require(
        len(station_ids) == len(set(station_ids)), "rail station ids are not unique"
    )
    station_set = set(station_ids)
    segment_ids = [str(edge["id"]) for edge in rail["edges"]]
    require(
        len(segment_ids) == len(set(segment_ids)), "rail segment ids are not unique"
    )
    for edge in rail["edges"]:
        require(str(edge["source"]) in station_set, f"missing source for {edge['id']}")
        require(str(edge["target"]) in station_set, f"missing target for {edge['id']}")
        require(bool(edge.get("geometry")), f"missing geometry for {edge['id']}")
        require(bool(edge.get("routes")), f"missing routes for {edge['id']}")

    timeframe_ids = [str(tf["id"]).zfill(2) for tf in delays["timeframes"]]
    require(bool(timeframe_ids), "no rail delay timeframes")
    for timeframe_id in timeframe_ids:
        for field in ("edge_times", "edge_delays", "congestion"):
            values = delays.get(field, {}).get(timeframe_id, {})
            require(
                set(segment_ids) == set(values),
                f"{field}[{timeframe_id}] does not cover every rail segment",
            )
    require(
        set(segment_ids) == set(delays.get("segment_status", {})),
        "current segment status does not cover every rail segment",
    )
    for edge_id, status in delays["segment_status"].items():
        require(
            status.get("source") == "tfl_line_status",
            f"missing status source for {edge_id}",
        )
        require(status.get("estimate") is True, f"estimate flag missing for {edge_id}")
        if not status.get("available", True):
            require(
                status.get("estimated_delay_seconds") is None,
                f"closed segment {edge_id} has invented delay seconds",
            )

    frontend_nodes = {str(node["id"]): node for node in cartogram["nodes"]}
    frontend_edges = {str(edge["id"]): edge for edge in cartogram["edges"]}
    for station_id in station_ids:
        node = frontend_nodes.get(f"rail:{station_id}")
        require(node is not None, f"rail station {station_id} missing from frontend")
        require(
            set(timeframe_ids).issubset(node.get("layouts", {})),
            f"rail station {station_id} is missing animated layouts",
        )
    for segment_id in segment_ids:
        edge = frontend_edges.get(f"rail:{segment_id}")
        require(edge is not None, f"rail segment {segment_id} missing from frontend")
        require(
            set(timeframe_ids).issubset(edge.get("scheduled_delay_seconds", {})),
            f"rail segment {segment_id} is missing delay snapshots",
        )
        require(
            edge.get("current_status") is not None,
            f"rail segment {segment_id} lacks status",
        )

    summary = cartogram.get("network_summary", {})
    require(
        summary.get("rail_nodes") == len(station_ids),
        "frontend rail-node count mismatch",
    )
    require(
        summary.get("rail_edges") == len(segment_ids),
        "frontend rail-edge count mismatch",
    )
    print(
        {
            "status": "ok",
            "rail_lines": summary.get("rail_lines"),
            "rail_stations": len(station_ids),
            "rail_segments": len(segment_ids),
            "timeframes": len(timeframe_ids),
            "segment_time_cells": len(segment_ids) * len(timeframe_ids),
            "timetable_coverage": delays.get("coverage"),
            "frontend_nodes": len(cartogram["nodes"]),
            "frontend_edges": len(cartogram["edges"]),
        }
    )


if __name__ == "__main__":
    main()
