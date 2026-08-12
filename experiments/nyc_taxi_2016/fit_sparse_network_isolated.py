"""Fit and checkpoint all 168 sparse-network states with bounded memory."""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
from pathlib import Path

import numpy as np
import pandas as pd

from spatialdeform import SpatialDeformer

from .config import load_config
from .geography import load_osm_reference
from .manifest import sparse_method, write_fit_manifest


def _fit_state(task):
    config_path, observations_path, weekday, hour = task
    config = load_config(config_path)
    nodes, edges = load_osm_reference(config)
    observations = pd.read_parquet(observations_path)
    slot = observations.loc[
        (observations.weekday == weekday) & (observations.hour == hour)
    ]
    model = SpatialDeformer(
        geo_weight=config.sparse.geo_weight,
        max_iter=config.sparse.max_iter,
        tol=config.sparse.tol,
    ).fit_sparse(
        nodes,
        edges,
        slot,
        edge_weight=config.sparse.edge_weight,
        displacement_smooth_weight=config.sparse.displacement_smooth_weight,
    )
    displacement = model.embedding_ - model.geographic_coordinates_
    lookup = {node: position for position, node in enumerate(model.node_ids_)}
    edge_pairs = np.asarray(
        [
            (lookup[source], lookup[target])
            for source, target in zip(edges.source, edges.target, strict=True)
        ],
        dtype=int,
    )
    local = displacement[edge_pairs[:, 0]] - displacement[edge_pairs[:, 1]]
    diagnostics = {
        "weekday": weekday,
        "hour": hour,
        "observed_pairs": len(slot),
        "stress": model.stress_,
        "normalized_stress": model.normalized_stress_,
        "displacement_rms_m": float(np.sqrt(np.mean(np.sum(displacement**2, axis=1)))),
        "local_difference_rms_m": float(np.sqrt(np.mean(np.sum(local**2, axis=1)))),
        "n_iter": model.n_iter_,
    }
    return weekday * 24 + hour, model.node_ids_, model.embedding_, diagnostics


def fit_all_states(config_path: Path) -> Path:
    """Fit 168 independent states and return the combined coordinates artifact."""
    config = load_config(config_path)
    observations_path = config.artifacts_dir / "sparse_node_observations.parquet"
    if not observations_path.is_file():
        raise FileNotFoundError(
            "Sparse observations are missing; run run_sparse_network --prepare-only"
        )
    checkpoint_dir = config.artifacts_dir / "sparse_slot_checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    tasks = [
        (config_path, observations_path, weekday, hour)
        for weekday in range(7)
        for hour in range(24)
    ]
    diagnostics: list[dict[str, float | int] | None] = [None] * 168
    context = mp.get_context("spawn")
    with context.Pool(processes=1, maxtasksperchild=1) as pool:
        for completed, result in enumerate(pool.imap(_fit_state, tasks), start=1):
            state, node_ids, coordinates, row = result
            np.savez_compressed(
                checkpoint_dir / f"state_{state:03d}.npz",
                node_ids=node_ids,
                coordinates=coordinates,
            )
            diagnostics[state] = row
            if completed % 12 == 0 or completed == 168:
                print(f"Completed {completed}/168 states", flush=True)
    stored = []
    for state in range(168):
        with np.load(
            checkpoint_dir / f"state_{state:03d}.npz", allow_pickle=True
        ) as item:
            stored.append((item["node_ids"].copy(), item["coordinates"].copy()))
    node_ids = stored[0][0]
    if any(not np.array_equal(item[0], node_ids) for item in stored[1:]):
        raise AssertionError("Node ordering changed across sparse state fits")
    coordinates = np.stack([item[1] for item in stored])
    coordinates_path = config.artifacts_dir / "sparse_network_cartograms.npz"
    np.savez_compressed(
        coordinates_path,
        node_ids=node_ids,
        coordinates=coordinates,
    )
    diagnostics_path = config.artifacts_dir / "sparse_fit_diagnostics.csv"
    pd.DataFrame(diagnostics).to_csv(diagnostics_path, index=False)
    method = sparse_method(config)
    (config.artifacts_dir / "sparse_method.json").write_text(
        json.dumps(method, indent=2, sort_keys=True) + "\n"
    )
    _, edges = load_osm_reference(config)
    write_fit_manifest(
        config,
        node_count=len(node_ids),
        edge_count=len(edges),
        state_count=168,
        output_paths=[coordinates_path, diagnostics_path],
    )
    return coordinates_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", type=Path, default=Path(__file__).with_name("config.toml")
    )
    args = parser.parse_args()
    fit_all_states(args.config)


if __name__ == "__main__":
    main()
