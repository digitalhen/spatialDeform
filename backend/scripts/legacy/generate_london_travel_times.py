#!/usr/bin/env python3
"""Generate raw TravelTime driving times for London adjacent street edges."""

from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path

from traveltimepy import Client
from traveltimepy.errors import TravelTimeApiError
from traveltimepy.requests.common import Coordinates, DrivingTrafficModel, Location, Property
from traveltimepy.requests.time_filter import TimeFilterDepartureSearch
from traveltimepy.requests.transportation import Driving

DEFAULT_DATA_DIR = Path(__file__).resolve().parents[1] / "frontend" / "public" / "data"
DEFAULT_ENV_PATH = Path(__file__).resolve().parent / ".env"
DEFAULT_OUTPUT_PATH = DEFAULT_DATA_DIR / "london.raw-driving-times.json"


def load_env(path: Path) -> dict[str, str]:
    values = {}
    if not path.exists():
        return values

    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        values[key.strip()] = value.strip().strip("\"'")
    return values


def credentials(env: dict[str, str]) -> tuple[str | None, str | None]:
    app_id = (
        env.get("TRAVEL_TIME_APP_ID")
        or env.get("TRAVELTIME_APP_ID")
        or env.get("TRAVEL_TIME_PROJECT")
    )
    api_key = (
        env.get("TRAVEL_TIME_API_KEY")
        or env.get("TRAVELTIME_API_KEY")
        or env.get("TRAVEL_TIME_API")
    )
    return app_id, api_key


def resolved_edge_id(properties: dict) -> str:
    return str(properties.get("id") or f"{properties['u']}-{properties['v']}")


def load_london_network(data_dir: Path) -> tuple[dict[str, tuple[float, float]], dict[str, dict[str, list[str]]]]:
    geojson = json.loads((data_dir / "london.geojson").read_text(encoding="utf-8"))
    nodes: dict[str, tuple[float, float]] = {}
    adjacency: dict[str, dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))

    for feature in geojson["features"]:
        properties = feature["properties"]
        if properties.get("feature_type") == "node":
            lon, lat = feature["geometry"]["coordinates"]
            nodes[str(properties["osmid"])] = (lat, lon)
        elif properties.get("feature_type") == "edge":
            origin = str(properties["u"])
            destination = str(properties["v"])
            adjacency[origin][destination].append(resolved_edge_id(properties))

    return nodes, adjacency


def valid_origins(nodes: dict[str, tuple[float, float]], adjacency: dict[str, dict[str, list[str]]]) -> list[str]:
    return [
        origin
        for origin, destinations in adjacency.items()
        if origin in nodes and any(destination in nodes for destination in destinations)
    ]


def build_batch(
    nodes: dict[str, tuple[float, float]],
    adjacency: dict[str, dict[str, list[str]]],
    origins: list[str],
    departure_time: datetime,
) -> tuple[list[Location], list[TimeFilterDepartureSearch]]:
    node_ids = set(origins)
    for origin in origins:
        node_ids.update(destination for destination in adjacency[origin] if destination in nodes)

    locations = [
        Location(id=node_id, coords=Coordinates(lat=lat, lng=lon))
        for node_id, (lat, lon) in sorted(nodes.items())
        if node_id in node_ids
    ]

    searches = []
    for origin in origins:
        destination_ids = sorted(destination for destination in adjacency[origin] if destination in nodes)
        searches.append(
            TimeFilterDepartureSearch(
                id=origin,
                departure_location_id=origin,
                arrival_location_ids=destination_ids,
                departure_time=departure_time,
                travel_time=3600,
                transportation=Driving(traffic_model=DrivingTrafficModel.BALANCED),
                properties=[Property.TRAVEL_TIME],
            )
        )

    return locations, searches


def throttle(started: float, completed_searches: int, max_hpm: int) -> None:
    target_elapsed = completed_searches / max_hpm * 60
    sleep_for = target_elapsed - (time.monotonic() - started)
    if sleep_for > 0:
        time.sleep(sleep_for)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate raw driving times for London adjacent edges.")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--env", type=Path, default=DEFAULT_ENV_PATH)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--batch-size", type=int, default=10, help="Matrix searches per HTTP request.")
    parser.add_argument("--max-hpm", type=int, default=60, help="TravelTime matrix-search hits per minute.")
    parser.add_argument("--limit-searches", type=int, default=None, help="Optional origin-search cap for testing.")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    nodes, adjacency = load_london_network(args.data_dir)
    origins = valid_origins(nodes, adjacency)
    if args.limit_searches is not None:
        origins = origins[: args.limit_searches]

    total_edges = sum(
        len(edge_ids)
        for origin in origins
        for destination, edge_ids in adjacency[origin].items()
        if destination in nodes
    )
    print(
        {
            "city": "london",
            "origin_searches": len(origins),
            "adjacent_edges": total_edges,
            "batch_size": args.batch_size,
            "max_hpm": args.max_hpm,
            "estimated_minutes": round(len(origins) / args.max_hpm, 2),
        }
    )

    if args.dry_run:
        return

    app_id, api_key = credentials(load_env(args.env))
    if not app_id or not api_key:
        raise SystemExit(
            "Missing credentials. Add TRAVEL_TIME_APP_ID and TRAVEL_TIME_API_KEY to scripts/.env "
            "(TRAVEL_TIME_PROJECT and TRAVEL_TIME_API are accepted aliases)."
        )

    departure_time = datetime.now()
    edge_times: dict[str, int] = {}
    unreachable: list[str] = []
    started = time.monotonic()
    completed_searches = 0

    with Client(app_id=app_id, api_key=api_key, max_rpm=args.max_hpm) as client:
        for batch_start in range(0, len(origins), args.batch_size):
            batch_origins = origins[batch_start : batch_start + args.batch_size]
            locations, searches = build_batch(nodes, adjacency, batch_origins, departure_time)

            try:
                response = client.time_filter(
                    locations=locations,
                    departure_searches=searches,
                    arrival_searches=[],
                )
            except TravelTimeApiError as error:
                print(f"TravelTime API error after {completed_searches} searches: {error}")
                raise

            for result in response.results:
                unreachable.extend(f"{result.search_id}-{destination}" for destination in result.unreachable)
                for location in result.locations:
                    if not location.properties:
                        continue
                    travel_time = location.properties[0].travel_time
                    for edge_id in adjacency[result.search_id][location.id]:
                        edge_times[edge_id] = travel_time

            completed_searches += len(searches)
            print(
                {
                    "completed_searches": completed_searches,
                    "edge_times": len(edge_times),
                    "unreachable": len(unreachable),
                    "elapsed_seconds": round(time.monotonic() - started, 1),
                },
                flush=True,
            )
            throttle(started, completed_searches, args.max_hpm)

    payload = {
        "city": "london",
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "departure_time": departure_time.isoformat(timespec="seconds"),
        "transportation": "driving",
        "traffic_model": "balanced",
        "edges": edge_times,
        "unreachable": unreachable,
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
    print(
        {
            "output": str(args.output),
            "edge_times": len(edge_times),
            "unreachable": len(unreachable),
            "elapsed_seconds": round(time.monotonic() - started, 1),
        }
    )


if __name__ == "__main__":
    main()
