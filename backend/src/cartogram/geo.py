"""Geographic projection and distance helpers."""

from __future__ import annotations

import math

import numpy as np

EARTH_R = 6371000.0  # metres


def haversine_m(lon1: float, lat1: float, lon2: float, lat2: float) -> float:
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlam = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dlam / 2) ** 2
    return 2 * EARTH_R * math.asin(math.sqrt(a))


def polyline_length_m(coords: list[list[float]]) -> float:
    """Length of a [[lon, lat], ...] polyline in metres."""
    total = 0.0
    for (lon1, lat1), (lon2, lat2) in zip(coords[:-1], coords[1:]):
        total += haversine_m(lon1, lat1, lon2, lat2)
    return total


def geo_meters(lonlat: np.ndarray) -> np.ndarray:
    """Equirectangular projection of lon/lat (N x 2) to a metric plane (metres)."""
    lat0 = math.radians(float(lonlat[:, 1].mean()))
    x = np.radians(lonlat[:, 0]) * math.cos(lat0) * EARTH_R
    y = np.radians(lonlat[:, 1]) * EARTH_R
    return np.column_stack([x, y])


def pairwise_dist(x: np.ndarray) -> np.ndarray:
    diff = x[:, None, :] - x[None, :, :]
    return np.sqrt(np.maximum((diff ** 2).sum(-1), 0.0))
