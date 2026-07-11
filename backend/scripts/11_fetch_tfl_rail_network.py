#!/usr/bin/env python3
"""Fetch TfL rail topology, timetables, and current segment-level status data."""

from __future__ import annotations

import _bootstrap  # noqa: F401
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone

from cartogram import config
from cartogram.io import write_json
from cartogram.rail import RAIL_MODES, build_rail_network, build_segment_delay_document
from cartogram.tfl import TflClient, credentials, load_env

DIRECTIONS = ("outbound", "inbound")


def fetch_rail_data(
    client: TflClient,
    city: str,
    *,
    modes: tuple[str, ...] = RAIL_MODES,
    workers: int = 8,
) -> tuple[dict, dict, dict]:
    mode_path = ",".join(modes)
    lines = sorted(
        client.get_json(f"/Line/Mode/{mode_path}"), key=lambda line: line["id"]
    )
    sequences: dict[tuple[str, str], dict] = {}
    statuses: dict[str, list[dict]] = {}
    for line in lines:
        line_id = str(line["id"])
        for direction in DIRECTIONS:
            try:
                sequences[(line_id, direction)] = client.get_json(
                    f"/Line/{line_id}/Route/Sequence/{direction}"
                )
            except RuntimeError as error:
                if "HTTP 400" not in str(error) and "HTTP 404" not in str(error):
                    raise
        statuses[line_id] = client.get_json(
            f"/Line/{line_id}/Status",
            params={"detail": "true"},
            cache_max_age_seconds=60,
        )
        print(
            {
                "rail_line": line_id,
                "of": len(lines),
                "sequence_documents": len(sequences),
            },
            flush=True,
        )

    network, routes = build_rail_network(city, lines, sequences)
    origins = sorted(
        {
            (str(route["line"]), str(route["stops"][0]))
            for route in routes
            if route.get("stops")
        }
    )
    timetable_documents: list[dict] = []
    misses = 0

    def fetch_timetable(item: tuple[str, str]):
        line_id, origin = item
        try:
            return client.get_json(f"/Line/{line_id}/Timetable/{origin}")
        except RuntimeError as error:
            if "HTTP 400" in str(error) or "HTTP 404" in str(error):
                return None
            raise

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(fetch_timetable, origin): origin for origin in origins}
        for index, future in enumerate(as_completed(futures), 1):
            document = future.result()
            if document is None:
                misses += 1
            else:
                timetable_documents.append(document)
            if index % 20 == 0 or index == len(origins):
                print(
                    {
                        "rail_timetables": index,
                        "of": len(origins),
                        "misses": misses,
                    },
                    flush=True,
                )

    captured_at = datetime.now(timezone.utc).isoformat()
    delays = build_segment_delay_document(
        city,
        network,
        routes,
        timetable_documents,
        statuses,
        captured_at=captured_at,
    )
    raw = {
        "version": "0.2",
        "city": city,
        "generated_at": captured_at,
        "modes": list(modes),
        "lines": lines,
        "routes": routes,
        "line_status_documents": statuses,
        "timetable_fetches": len(origins),
        "timetable_misses": misses,
    }
    return network, delays, raw


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Fetch TfL rail network and segment delays."
    )
    parser.add_argument("--city", default=config.DEFAULT_CITY)
    parser.add_argument("--max-rpm", type=int, default=None)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--modes", default=",".join(RAIL_MODES))
    args = parser.parse_args()

    auth = credentials(load_env())
    if not auth:
        print({"warning": "No TFL_APP_KEY found; anonymous throttle"})
    client = TflClient(auth=auth, max_rpm=args.max_rpm)
    modes = tuple(mode.strip() for mode in args.modes.split(",") if mode.strip())
    network, delays, raw = fetch_rail_data(
        client,
        args.city,
        modes=modes,
        workers=args.workers,
    )

    raw_dir = config.RAW / f"{args.city}-rail-raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    raw_path = write_json(raw_dir / f"{args.city}-rail-snapshot.json", raw)
    network_path = write_json(config.INTERIM / config.TRAIN_NETWORK, network)
    delays_path = write_json(config.INTERIM / config.TRAIN_SEGMENT_DELAYS, delays)
    print(
        {
            "raw": str(raw_path),
            "network": str(network_path),
            "delays": str(delays_path),
            "lines": len(raw["lines"]),
            "stations": len(network["nodes"]),
            "segments": len(network["edges"]),
            "coverage": delays["coverage"],
        }
    )


if __name__ == "__main__":
    main()
