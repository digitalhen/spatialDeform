"""Convert raw delay summaries into frontend visual states."""

from __future__ import annotations

from typing import TypedDict


class DelayState(TypedDict):
    timestamp: str
    raw_average_delay: float
    delay_bucket: str
    visual_intensity: float


BUCKET_INTENSITY = {
    "low": 0.0,
    "peak": 1.0,
    "daytime": 0.62,
    "easing": 0.36,
}


def bucket_for_hour(hour: str) -> str:
    hour = str(hour).zfill(2)
    if hour == "05":
        return "low"
    if hour == "08":
        return "peak"
    if hour in {"11", "14", "17", "18", "21"}:
        return "daytime"
    if hour == "23":
        return "easing"
    return "daytime"


def state_for_hour(hour: str, raw_average_delay: float) -> DelayState:
    bucket = bucket_for_hour(hour)
    return {
        "timestamp": f"{str(hour).zfill(2)}:00",
        "raw_average_delay": round(float(raw_average_delay), 6),
        "delay_bucket": bucket,
        "visual_intensity": BUCKET_INTENSITY[bucket],
    }
