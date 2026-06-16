#!/usr/bin/env python3
"""Sample landmark + anchor stops for landmark MDS.

Landmarks are the pivots the embedding is built from (farthest-point spread,
high degree); anchors are the subset pinned hard to geography. Writes
`data/interim/bus-network-anchors.json` with landmarks, anchors and per-node
importance.
"""

from __future__ import annotations

import _bootstrap  # noqa: F401
import argparse

from cartogram import config
from cartogram.io import read_json, write_json
from cartogram.sampling import sample_landmarks


def main() -> None:
    parser = argparse.ArgumentParser(description="Sample landmark/anchor stops.")
    parser.add_argument("--city", default=config.DEFAULT_CITY)
    parser.add_argument("--landmarks", type=int, default=config.N_LANDMARKS)
    parser.add_argument("--anchors", type=int, default=config.N_ANCHORS)
    args = parser.parse_args()

    net = read_json(config.INTERIM / config.BUS_NETWORK)
    landmarks, anchors, importance = sample_landmarks(net, args.landmarks, args.anchors)
    payload = {"version": "0.1", "city": args.city,
               "landmarks": landmarks, "anchors": anchors, "importance": importance}
    out = write_json(config.INTERIM / config.ANCHORS, payload)
    print(f"wrote {out}: {len(landmarks)} landmarks, {len(anchors)} anchors")


if __name__ == "__main__":
    main()
