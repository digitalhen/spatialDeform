#!/usr/bin/env python3
"""Run the TfL multimodal cartogram pipeline end to end.

Steps 02..07 build the bus graph, derive hourly run times from TfL timetables
(step 03 calls the live API), sample landmarks, compute node->landmark matrices,
solve the landmark MDS layout, and export the frontend JSON. Pass --with-fetch
to also run 01 (download the bus topology). All steps need TFL_APP_KEY in .env.

    python scripts/run_pipeline.py --with-fetch --city london
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent

MVP_STEPS = [
    "02_build_bus_network.py",
    "03_generate_hourly_edge_times.py",
    "04_sample_anchor_stops.py",
    "05_compute_travel_time_matrices.py",
    "06_compute_geo_regularised_mds.py",
    "07_export_frontend_json.py",
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the cartogram pipeline.")
    parser.add_argument("--city", default="london")
    parser.add_argument(
        "--with-fetch", action="store_true", help="Also run 01 (live TfL fetch)."
    )
    parser.add_argument(
        "--with-rail",
        action="store_true",
        help="Fetch rail topology, timetables, and current segment status before export.",
    )
    args = parser.parse_args()

    steps = (["01_fetch_tfl_static_data.py"] if args.with_fetch else []) + MVP_STEPS
    if args.with_rail:
        steps.insert(
            steps.index("07_export_frontend_json.py"), "11_fetch_tfl_rail_network.py"
        )
        steps.append("12_validate_multimodal_e2e.py")
    for step in steps:
        print(f"\n=== {step} ===", flush=True)
        cmd = [sys.executable, str(SCRIPTS / step)]
        if step != "01_fetch_tfl_static_data.py":
            cmd += ["--city", args.city]
        result = subprocess.run(cmd)
        if result.returncode != 0:
            raise SystemExit(f"{step} failed with code {result.returncode}")
    print("\npipeline complete.")


if __name__ == "__main__":
    main()
