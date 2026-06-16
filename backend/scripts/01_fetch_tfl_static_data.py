#!/usr/bin/env python3
"""Fetch the static TfL bus network (stops, segments, route patterns).

Walks every bus line's route sequences and writes:
  - `data/raw/<city>-bus-raw/<city>-bus.geojson`   (stops as nodes, segments as edges)
  - `data/raw/<city>-bus-raw/<city>-bus-routes.json` (per line/direction ordered stops)

The routes file drives the timetable step (03), which needs each line's origin
stop and stop ordering. Requires TFL_APP_KEY in backend/.env.
"""

from __future__ import annotations

import _bootstrap  # noqa: F401
import argparse
import json

from cartogram import config
from cartogram.tfl import TflClient, credentials, load_env

DIRECTIONS = ("outbound", "inbound")


def add_stop(stops: dict[str, dict], stop: dict) -> str | None:
    sid = stop.get("id") or stop.get("naptanId")
    lat, lon = stop.get("lat"), stop.get("lon")
    if not sid or lat is None or lon is None:
        return None
    sid = str(sid)
    if sid not in stops:
        stops[sid] = {"id": sid, "name": stop.get("name") or stop.get("commonName") or sid,
                      "lat": float(lat), "lon": float(lon), "lines": set()}
    return sid


def build(client: TflClient, line_limit: int | None):
    lines = sorted(line["id"] for line in client.get_json("/Line/Mode/bus"))
    if line_limit:
        lines = lines[:line_limit]
    stops: dict[str, dict] = {}
    edges: dict[tuple[str, str], dict] = {}
    routes: list[dict] = []

    for n, line_id in enumerate(lines, 1):
        for direction in DIRECTIONS:
            try:
                data = client.get_json(f"/Line/{line_id}/Route/Sequence/{direction}")
            except RuntimeError as err:
                if "HTTP 404" in str(err) or "HTTP 400" in str(err):
                    continue
                raise
            for seq in (data or {}).get("stopPointSequences", []):
                ids = []
                for sp in seq.get("stopPoint", []):
                    sid = add_stop(stops, sp)
                    if sid:
                        stops[sid]["lines"].add(line_id)
                        ids.append(sid)
                if len(ids) >= 2:
                    routes.append({"line": line_id, "direction": direction, "stops": ids})
                for u, v in zip(ids[:-1], ids[1:]):
                    if u != v:
                        edges.setdefault((u, v), {"lines": set()})["lines"].add(line_id)
        if n == 1 or n % 50 == 0 or n == len(lines):
            print({"lines": n, "of": len(lines), "stops": len(stops), "edges": len(edges)}, flush=True)
    return stops, edges, routes


def to_geojson(stops: dict[str, dict], edges: dict[tuple[str, str], dict]) -> dict:
    features = []
    for sid, s in sorted(stops.items()):
        features.append({"type": "Feature",
                         "geometry": {"type": "Point", "coordinates": [s["lon"], s["lat"]]},
                         "properties": {"feature_type": "node", "osmid": sid,
                                        "name": s["name"], "lines": sorted(s["lines"])}})
    for (u, v), e in sorted(edges.items()):
        if u in stops and v in stops:
            features.append({"type": "Feature",
                             "geometry": {"type": "LineString", "coordinates": [
                                 [stops[u]["lon"], stops[u]["lat"]],
                                 [stops[v]["lon"], stops[v]["lat"]]]},
                             "properties": {"feature_type": "edge", "id": f"{u}-{v}",
                                            "u": u, "v": v, "mode": "bus",
                                            "lines": sorted(e["lines"])}})
    return {"type": "FeatureCollection", "features": features}


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch TfL bus network.")
    parser.add_argument("--city", default=config.DEFAULT_CITY)
    parser.add_argument("--max-rpm", type=int, default=None)
    parser.add_argument("--limit-lines", type=int, default=None)
    args = parser.parse_args()

    auth = credentials(load_env())
    if not auth:
        print({"warning": "No TFL_APP_KEY found; anonymous throttle"})
    client = TflClient(auth=auth, max_rpm=args.max_rpm)

    stops, edges, routes = build(client, args.limit_lines)
    out_dir = config.RAW / f"{args.city}-bus-raw"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{args.city}-bus.geojson").write_text(
        json.dumps(to_geojson(stops, edges), separators=(",", ":")), encoding="utf-8")
    (out_dir / f"{args.city}-bus-routes.json").write_text(
        json.dumps({"version": "0.1", "city": args.city, "routes": routes},
                   separators=(",", ":")), encoding="utf-8")
    print({"stops": len(stops), "edges": len(edges), "routes": len(routes)})


if __name__ == "__main__":
    main()
