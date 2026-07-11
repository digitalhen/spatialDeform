"""Typed schemas for the pipeline's intermediate and output JSON."""

from __future__ import annotations

from typing import TypedDict


class Node(TypedDict, total=False):
    id: str
    name: str
    lat: float
    lon: float
    type: str
    naptan_id: str
    anchor: bool
    importance: float
    mode: str
    modes: list[str]
    lines: list[str]


class Edge(TypedDict, total=False):
    id: str
    source: str
    target: str
    routes: list[str]
    direction: str
    sequence: int
    length_m: float
    geometry: list[list[float]]  # [[lon, lat], ...]
    travel_times: dict[str, float]  # timeframe_id -> seconds
    mode: str
    modes: list[str]


class Timeframe(TypedDict):
    id: str
    label: str


class BusNetwork(TypedDict, total=False):
    version: str
    city: str
    nodes: list[Node]
    edges: list[Edge]
    timeframes: list[Timeframe]


class HourlyEdgeTimes(TypedDict):
    version: str
    city: str
    unit: str
    timeframes: list[Timeframe]
    # timeframe_id -> { edge_id -> seconds }
    edge_times: dict[str, dict[str, float]]


# --- Frontend output -------------------------------------------------------


class OutNode(TypedDict, total=False):
    id: str
    name: str | None
    lat: float
    lon: float
    anchor: bool
    layouts: dict[str, list[float]]  # timeframe_id -> [x, y] (0..1)
    type: str
    mode: str
    modes: list[str]
    routes: list[str]


class OutEdge(TypedDict, total=False):
    id: str
    source: str
    target: str
    routes: list[str]
    geometry: list[list[float]]
    congestion: dict[str, float]  # timeframe_id -> 0..1
    mode: str
    modes: list[str]
    travel_times: dict[str, float]
    scheduled_delay_seconds: dict[str, float]
    current_status: dict


class Cartogram(TypedDict):
    version: str
    city: str
    timeframes: list[Timeframe]
    nodes: list[OutNode]
    edges: list[OutEdge]
