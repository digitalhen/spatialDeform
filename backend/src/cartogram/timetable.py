"""Derive per-segment, per-hour bus run times from TfL timetable responses.

A timetable's `stationIntervals` give cumulative `timeToArrival` (minutes) along a
stop pattern; `schedules[].knownJourneys` map each departure `hour` to an
`intervalId`. Peak journeys reference slower interval patterns, so differencing
cumulative times per pattern and bucketing by departure hour yields the diurnal
"pulse" of scheduled run times between consecutive stops.
"""

from __future__ import annotations

from .config import SCHEDULE_PREFERENCE, TIMEFRAME_HOURS


def nearest_hour(h: int) -> int:
    return min(TIMEFRAME_HOURS, key=lambda x: abs(x - h))


def _pick_schedule(schedules: list[dict]) -> dict | None:
    by_name = {s.get("name"): s for s in schedules}
    for pref in SCHEDULE_PREFERENCE:
        if pref in by_name:
            return by_name[pref]
    return schedules[0] if schedules else None


def accumulate(timetable_doc: dict, acc: dict[tuple[str, int], list[float]]) -> None:
    """Fold one `/Line/{id}/Timetable/{stop}` response into `acc`, a map of
    (edge_id, hour) -> [sum_seconds, count]."""
    tb = timetable_doc.get("timetable") or {}
    dep = tb.get("departureStopId")
    if not dep:
        return

    for route in tb.get("routes", []):
        # intervalId -> list of (edge_id, seconds) along that stop pattern.
        interval_segs: dict[str, list[tuple[str, float]]] = {}
        for si in route.get("stationIntervals", []):
            ivs = si.get("intervals", [])
            seq = [dep] + [iv.get("stopId") for iv in ivs]
            times = [0.0] + [float(iv.get("timeToArrival", 0)) for iv in ivs]
            segs: list[tuple[str, float]] = []
            for k in range(len(seq) - 1):
                a, b = seq[k], seq[k + 1]
                if a and b:
                    segs.append((f"{a}-{b}", max((times[k + 1] - times[k]) * 60.0, 5.0)))
            interval_segs[str(si.get("id"))] = segs

        sched = _pick_schedule(route.get("schedules", []))
        if not sched:
            continue
        for kj in sched.get("knownJourneys", []):
            try:
                hour = int(kj.get("hour", 0)) % 24
            except (TypeError, ValueError):
                continue
            bucket = nearest_hour(hour)
            for eid, sec in interval_segs.get(str(kj.get("intervalId")), []):
                cur = acc.get((eid, bucket))
                if cur:
                    cur[0] += sec
                    cur[1] += 1
                else:
                    acc[(eid, bucket)] = [sec, 1]


def to_hourly(acc: dict[tuple[str, int], list[float]], city: str) -> dict:
    """Collapse the accumulator into a HourlyEdgeTimes document."""
    timeframes = [{"id": f"{h:02d}", "label": f"{h:02d}:00"} for h in TIMEFRAME_HOURS]
    edge_times: dict[str, dict[str, float]] = {f"{h:02d}": {} for h in TIMEFRAME_HOURS}
    for (eid, hour), (total, count) in acc.items():
        if count:
            edge_times[f"{hour:02d}"][eid] = round(total / count, 1)
    return {"version": "0.1", "city": city, "unit": "seconds",
            "timeframes": timeframes, "edge_times": edge_times}
