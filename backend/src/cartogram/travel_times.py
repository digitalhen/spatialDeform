"""Hourly edge travel-time modelling and congestion derivation."""

from __future__ import annotations

import numpy as np

from . import config
from .schemas import BusNetwork, Edge, HourlyEdgeTimes, Timeframe


def free_flow_seconds(edges: list[Edge], ref_speed: float) -> dict[str, float]:
    """Free-flow time per edge from its length and a reference speed (m/s)."""
    out: dict[str, float] = {}
    for e in edges:
        length = float(e.get("length_m") or 0.0)
        out[e["id"]] = max(length / ref_speed, 0.1) if length > 0 else 30.0
    return out


def synthetic_hourly(
    net: BusNetwork,
    ref_speed: float,
    diurnal: dict[str, tuple[str, float]] | None = None,
    jitter: float = 0.15,
    seed: int = 7,
) -> HourlyEdgeTimes:
    """Build a synthetic diurnal travel-time profile for the MVP.

    Each edge's free-flow time is multiplied by a per-timeframe congestion factor
    with mild per-edge random jitter, so corridors slow down at different rates
    around the global rush-hour peaks defined in config.DIURNAL.
    """
    diurnal = diurnal or config.DIURNAL
    rng = np.random.default_rng(seed)
    ff = free_flow_seconds(net["edges"], ref_speed)
    edge_ids = [e["id"] for e in net["edges"]]
    # Stable per-edge jitter so edges keep their "character" across hours.
    edge_bias = {eid: 1.0 + jitter * (rng.random() - 0.5) * 2 for eid in edge_ids}

    timeframes: list[Timeframe] = []
    edge_times: dict[str, dict[str, float]] = {}
    for tf_id, (label, mult) in diurnal.items():
        timeframes.append({"id": tf_id, "label": label})
        # Jitter only the congested portion, never below free-flow.
        congested = mult > 1.0
        times: dict[str, float] = {}
        for eid in edge_ids:
            m = 1.0 + (mult - 1.0) * edge_bias[eid] if congested else mult
            times[eid] = round(ff[eid] * max(m, 1.0), 1)
        edge_times[tf_id] = times

    return {
        "version": "0.1",
        "city": net.get("city", config.DEFAULT_CITY),
        "unit": "seconds",
        "timeframes": timeframes,
        "edge_times": edge_times,
    }


def time_arrays(
    edges: list[Edge],
    hourly: HourlyEdgeTimes,
) -> tuple[list[str], dict[str, np.ndarray], np.ndarray]:
    """Per-timeframe edge-time arrays (seconds) in `edges` order, plus the
    free-flow array (per-edge min across timeframes)."""
    tf_ids = [tf["id"] for tf in hourly["timeframes"]]
    e_count = len(edges)
    lengths = np.array([float(e.get("length_m") or 0.0) for e in edges])

    times: dict[str, np.ndarray] = {}
    for tf in tf_ids:
        m = hourly["edge_times"].get(tf, {})
        arr = np.array([m.get(e["id"], np.nan) for e in edges], dtype=float)
        times[tf] = arr

    stacked = np.vstack([times[tf] for tf in tf_ids]) if tf_ids else np.zeros((1, e_count))
    with np.errstate(all="ignore"):
        free = np.nanmin(stacked, axis=0)
    fallback = np.maximum(lengths / config.V_FALLBACK, 1e-3)
    free = np.where(np.isfinite(free), free, fallback)
    free = np.maximum(free, 1e-3)

    for tf in tf_ids:
        times[tf] = np.where(np.isfinite(times[tf]), times[tf], free)
        if config.TRAVEL_TIME_CONTRAST != 1.0 or config.TRAVEL_TIME_DIURNAL_BLEND:
            ratio = np.where(free > 0, times[tf] / free, 1.0)
            global_ratio = float(config.DIURNAL.get(tf, (tf, 1.0))[1])
            amplified = (
                1.0
                + (ratio - 1.0) * config.TRAVEL_TIME_CONTRAST
                + (global_ratio - 1.0) * config.TRAVEL_TIME_DIURNAL_BLEND
            )
            amplified = np.clip(amplified, 1.0, config.MAX_TRAVEL_TIME_RATIO)
            times[tf] = free * amplified
    return tf_ids, times, free


def congestion(times: dict[str, np.ndarray], free: np.ndarray) -> dict[str, np.ndarray]:
    """Per-timeframe per-edge congestion 0..1 (delay ratio vs free-flow,
    normalised by the 95th percentile across all timeframes)."""
    ratios = {tf: np.where(free > 0, arr / free, 1.0) for tf, arr in times.items()}
    allr = np.concatenate(list(ratios.values())) if ratios else np.array([1.0])
    span = max(float(np.percentile(allr, 95)) - 1.0, 1e-6)
    return {tf: np.clip((r - 1.0) / span, 0.0, 1.0) for tf, r in ratios.items()}
