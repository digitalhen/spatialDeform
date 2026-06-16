"""Convert raw delay summaries into frontend visual states."""

from __future__ import annotations

from typing import TypedDict


class DelayState(TypedDict):
    timestamp: str
    raw_average_delay: float
    delay_bucket: str
    visual_intensity: float
    bucket_id: str
    display_label: str
    timestamp_range: str
    animation_order: int


class TemporalBucketDef(TypedDict):
    bucket_id: str
    display_label: str
    timestamp_range: str
    representative_hour: str
    animation_order: int


BUCKET_INTENSITY = {
    "low": 0.0,
    "peak": 1.0,
    "daytime": 0.62,
    "easing": 0.36,
}

TEMPORAL_BUCKETS: list[TemporalBucketDef] = [
    {
        "bucket_id": "low",
        "display_label": "LOW-DELAY BASELINE",
        "timestamp_range": "05:00",
        "representative_hour": "05",
        "animation_order": 0,
    },
    {
        "bucket_id": "peak",
        "display_label": "PEAK DELAY",
        "timestamp_range": "08:00",
        "representative_hour": "08",
        "animation_order": 1,
    },
    {
        "bucket_id": "daytime",
        "display_label": "STABLE DAYTIME DELAY",
        "timestamp_range": "11:00–21:00",
        "representative_hour": "14",
        "animation_order": 2,
    },
    {
        "bucket_id": "easing",
        "display_label": "EASING LATE-EVENING DELAY",
        "timestamp_range": "23:00",
        "representative_hour": "23",
        "animation_order": 3,
    },
]

_BUCKET_BY_ID = {b["bucket_id"]: b for b in TEMPORAL_BUCKETS}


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


def bucket_meta(bucket_id: str) -> TemporalBucketDef:
    return _BUCKET_BY_ID[bucket_id]


def state_for_hour(hour: str, raw_average_delay: float) -> DelayState:
    bucket = bucket_for_hour(hour)
    meta = bucket_meta(bucket)
    return {
        "timestamp": f"{str(hour).zfill(2)}:00",
        "raw_average_delay": round(float(raw_average_delay), 6),
        "delay_bucket": bucket,
        "visual_intensity": BUCKET_INTENSITY[bucket],
        "bucket_id": meta["bucket_id"],
        "display_label": meta["display_label"],
        "timestamp_range": meta["timestamp_range"],
        "animation_order": meta["animation_order"],
    }


def build_temporal_buckets(
    delay_by_hour: dict[str, float],
) -> list[dict[str, object]]:
    """Build canonical bucket list for the frontend interaction model."""
    out: list[dict[str, object]] = []
    for meta in sorted(TEMPORAL_BUCKETS, key=lambda b: b["animation_order"]):
        rep = meta["representative_hour"]
        raw = delay_by_hour.get(rep, 0.0)
        bucket_id = meta["bucket_id"]
        out.append({
            "bucket_id": bucket_id,
            "display_label": meta["display_label"],
            "timestamp_range": meta["timestamp_range"],
            "representative_timeframe_id": rep,
            "raw_average_delay": round(float(raw), 6),
            "visual_intensity": BUCKET_INTENSITY[bucket_id],
            "animation_order": meta["animation_order"],
        })
    return out
