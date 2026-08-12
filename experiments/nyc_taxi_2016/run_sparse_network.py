"""Prepare coordinate-level taxi observations for the sparse network solver."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from .config import ExperimentConfig, load_config
from .geography import load_manhattan_boundary, load_osm_reference
from .manifest import write_prepare_manifest
from .sparse_network import (
    calibrate_reference_speed,
    canonical_sparse_observations,
    filter_trips_to_boundary,
    regularize_observations_against_network,
    snap_trip_coordinates,
    sparse_slot_report,
)


def prepare_observations(input_csv: Path, config: ExperimentConfig) -> Path:
    """Build robust sparse node-pair observations and their audit artifacts."""
    raw = pd.read_csv(input_csv)
    required = {
        "pickup_datetime",
        "trip_duration",
        "pickup_longitude",
        "pickup_latitude",
        "dropoff_longitude",
        "dropoff_latitude",
    }
    missing = required.difference(raw.columns)
    if missing:
        raise ValueError(f"Input CSV is missing required fields: {sorted(missing)}")
    trips = raw.rename(
        columns={"pickup_datetime": "pickup_at", "trip_duration": "duration_s"}
    )
    pickup_at = pd.to_datetime(trips["pickup_at"], errors="coerce")
    duration = pd.to_numeric(trips["duration_s"], errors="coerce")
    valid = pickup_at.notna() & duration.between(
        config.filter.min_duration_s,
        config.filter.max_duration_s,
        inclusive="both",
    )
    trips = trips.loc[valid].copy()
    boundary = load_manhattan_boundary(config)
    trips, boundary_audit = filter_trips_to_boundary(trips, boundary)
    nodes, edges = load_osm_reference(config)
    snapped, snap_audit = snap_trip_coordinates(trips, nodes)
    speed = calibrate_reference_speed(snapped, nodes, edges)
    observations = canonical_sparse_observations(snapped, metres_per_second=speed)
    observations = regularize_observations_against_network(
        observations,
        nodes,
        edges,
        prior_count=config.sparse.prior_count,
        lower_quantile=config.sparse.ratio_lower_quantile,
        upper_quantile=config.sparse.ratio_upper_quantile,
    )
    config.artifacts_dir.mkdir(parents=True, exist_ok=True)
    destination = config.artifacts_dir / "sparse_node_observations.parquet"
    observations.to_parquet(destination, index=False)
    sparse_slot_report(observations, len(nodes)).to_csv(
        config.artifacts_dir / "sparse_slot_report.csv", index=False
    )
    pd.concat([boundary_audit, snap_audit], axis=1).assign(
        reference_speed_mps=speed
    ).to_csv(config.artifacts_dir / "sparse_snap_audit.csv", index=False)
    retained_dates = pd.to_datetime(snapped["pickup_at"], errors="coerce")
    write_prepare_manifest(
        config,
        input_csv=input_csv,
        input_rows=len(raw),
        retained_rows=len(snapped),
        date_min=retained_dates.min().isoformat(),
        date_max=retained_dates.max().isoformat(),
    )
    return destination


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("csv", type=Path)
    parser.add_argument(
        "--config", type=Path, default=Path(__file__).with_name("config.toml")
    )
    args = parser.parse_args()
    prepare_observations(args.csv, load_config(args.config))


if __name__ == "__main__":
    main()
