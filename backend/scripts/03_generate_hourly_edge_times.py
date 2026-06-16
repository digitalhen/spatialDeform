#!/usr/bin/env python3
"""Derive hourly bus edge travel times from TfL timetables.

Reads the per-line route patterns (step 01), fetches each line's timetable from
its origin stop, and folds the scheduled inter-stop run times into per-hour
buckets (config.TIMEFRAME_HOURS). Writes `data/interim/hourly-edge-times.json`.

Falls back to a synthetic diurnal profile only if no route file exists.
"""

from __future__ import annotations

import _bootstrap  # noqa: F401
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed

from cartogram import config
from cartogram.io import read_json, write_json
from cartogram.timetable import accumulate, to_hourly
from cartogram.tfl import TflClient


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate hourly edge times from TfL timetables.")
    parser.add_argument("--city", default=config.DEFAULT_CITY)
    parser.add_argument("--max-rpm", type=int, default=None)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    routes_path = config.RAW / f"{args.city}-bus-raw" / f"{args.city}-bus-routes.json"
    if not routes_path.exists():
        raise SystemExit(f"missing {routes_path}; run 01_fetch_tfl_static_data.py first.")
    routes = read_json(routes_path)["routes"]

    # One timetable per (line, origin stop).
    origins = sorted({(r["line"], r["stops"][0]) for r in routes if r.get("stops")})
    print(f"{args.city}: {len(routes)} route patterns, {len(origins)} timetable fetches")

    client = TflClient(max_rpm=args.max_rpm)
    acc: dict[tuple[str, int], list[float]] = {}
    misses = 0

    def fetch(item):
        line, origin = item
        try:
            return client.get_json(f"/Line/{line}/Timetable/{origin}")
        except RuntimeError as err:
            if "HTTP 404" in str(err) or "HTTP 400" in str(err):
                return None
            raise

    # Fetch in parallel (cached calls return instantly); fold results in the
    # main thread since the accumulator isn't thread-safe.
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(fetch, item): item for item in origins}
        for n, fut in enumerate(as_completed(futures), 1):
            tt = fut.result()
            if tt is None:
                misses += 1
            else:
                accumulate(tt, acc)
            if n % 100 == 0 or n == len(origins):
                print({"fetched": n, "of": len(origins), "segments": len(acc),
                       "misses": misses}, flush=True)

    hourly = to_hourly(acc, args.city)
    covered = sorted({eid for (eid, _) in acc})
    out = write_json(config.INTERIM / config.HOURLY_EDGE_TIMES, hourly)
    print(f"wrote {out}: {len(hourly['timeframes'])} timeframes, {len(covered)} edges covered")


if __name__ == "__main__":
    main()
