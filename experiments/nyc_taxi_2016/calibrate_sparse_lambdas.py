"""Calibrate strong, spatially continuous sparse-network deformations."""

from __future__ import annotations

import itertools
import json
import multiprocessing as mp
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap, Normalize

from spatialdeform import SpatialDeformer

from .config import CalibrationConfig, load_config
from .geography import load_osm_reference

BG, FG = "#05070D", "#EAF5FF"
CMAP = LinearSegmentedColormap.from_list(
    "calibration_intensity", ["#193A63", "#5EA6FF", "#FF4D6D", "#FFD6DE"]
)
GALLERY_STATES = ((0, 8), (4, 18), (5, 22), (6, 13))
DAY_NAMES = ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")


@dataclass(frozen=True)
class Candidate:
    name: str
    edge_weight: float
    smooth_weight: float
    geo_weight: float


def candidates(settings: CalibrationConfig) -> list[Candidate]:
    """Return the deterministic grid plus explicit control configurations."""
    triples = list(
        itertools.product(
            settings.edge_weights, settings.smooth_weights, settings.geo_weights
        )
    )
    triples.extend(settings.controls)
    unique = list(dict.fromkeys(tuple(map(float, row)) for row in triples))
    return [
        Candidate(f"edge{edge:g}_smooth{smooth:g}_geo{geo:g}", edge, smooth, geo)
        for edge, smooth, geo in unique
    ]


def _indices(frame: pd.DataFrame, lookup: dict[object, int]) -> np.ndarray:
    return np.asarray(
        [
            (lookup[source], lookup[target])
            for source, target in zip(frame.source, frame.target, strict=True)
        ],
        dtype=int,
    )


def _fit_candidate(task):
    config_path, observations_path, candidate = task
    config = load_config(config_path)
    nodes, edges = load_osm_reference(config)
    observations = pd.read_parquet(observations_path)
    lookup = {node: position for position, node in enumerate(nodes.node_id)}
    reference = np.column_stack([nodes.geometry.x, nodes.geometry.y])
    edge_pairs = _indices(edges, lookup)
    edge_target = edges.length.to_numpy(dtype=float)
    rows = []
    gallery = {}
    for weekday in range(7):
        for hour in config.calibration.hours:
            slot = observations.loc[
                (observations.weekday == weekday) & (observations.hour == hour)
            ]
            model = SpatialDeformer(
                geo_weight=candidate.geo_weight,
                max_iter=config.sparse.max_iter,
                tol=config.sparse.tol,
            ).fit_sparse(
                nodes,
                edges,
                slot,
                edge_weight=candidate.edge_weight,
                displacement_smooth_weight=candidate.smooth_weight,
            )
            coordinates = model.embedding_
            displacement = coordinates - reference
            local = displacement[edge_pairs[:, 0]] - displacement[edge_pairs[:, 1]]
            edge_distance = np.linalg.norm(
                coordinates[edge_pairs[:, 0]] - coordinates[edge_pairs[:, 1]], axis=1
            )
            observation_pairs = _indices(slot, lookup)
            observation_distance = np.linalg.norm(
                coordinates[observation_pairs[:, 0]]
                - coordinates[observation_pairs[:, 1]],
                axis=1,
            )
            target = slot.value.to_numpy(dtype=float)
            confidence = slot.weight.to_numpy(dtype=float)
            observation_nrmse = np.sqrt(
                np.sum(confidence * (observation_distance - target) ** 2)
                / np.sum(confidence * target**2)
            )
            rows.append(
                {
                    "candidate": candidate.name,
                    "weekday": weekday,
                    "hour": hour,
                    "edge_weight": candidate.edge_weight,
                    "smooth_weight": candidate.smooth_weight,
                    "geo_weight": candidate.geo_weight,
                    "observation_nrmse": float(observation_nrmse),
                    "edge_length_rmse_m": float(
                        np.sqrt(np.mean((edge_distance - edge_target) ** 2))
                    ),
                    "local_difference_rms_m": float(
                        np.sqrt(np.mean(np.sum(local**2, axis=1)))
                    ),
                    "displacement_rms_m": float(
                        np.sqrt(np.mean(np.sum(displacement**2, axis=1)))
                    ),
                    "finite": bool(np.isfinite(coordinates).all()),
                    "n_iter": model.n_iter_,
                }
            )
            if (weekday, hour) in GALLERY_STATES:
                gallery[f"{weekday}_{hour}"] = coordinates
    return rows, gallery, model.node_ids_


def _summary(detail: pd.DataFrame, settings: CalibrationConfig) -> pd.DataFrame:
    summary = detail.groupby(
        ["candidate", "edge_weight", "smooth_weight", "geo_weight"],
        as_index=False,
    ).agg(
        observation_nrmse=("observation_nrmse", "mean"),
        edge_length_rmse_m=("edge_length_rmse_m", "mean"),
        local_difference_rms_m=("local_difference_rms_m", "mean"),
        local_difference_p90_m=("local_difference_rms_m", lambda x: x.quantile(0.9)),
        displacement_rms_m=("displacement_rms_m", "mean"),
        all_finite=("finite", "all"),
        median_iterations=("n_iter", "median"),
        max_iterations=("n_iter", "max"),
    )
    summary["accepted"] = (
        summary.displacement_rms_m.between(
            settings.displacement_min_m, settings.displacement_max_m
        )
        & summary.local_difference_rms_m.le(settings.local_mean_max_m)
        & summary.local_difference_p90_m.le(settings.local_p90_max_m)
        & summary.edge_length_rmse_m.le(settings.edge_rmse_max_m)
        & summary.observation_nrmse.le(settings.observation_nrmse_max)
        & summary.max_iterations.lt(300)
        & summary.all_finite
    )
    center = (settings.displacement_min_m + settings.displacement_max_m) / 2
    half_range = (settings.displacement_max_m - settings.displacement_min_m) / 2
    summary["selection_score"] = (
        (summary.displacement_rms_m - center).abs() / half_range
        + 0.50 * summary.local_difference_rms_m / settings.local_mean_max_m
        + 0.25 * summary.edge_length_rmse_m / settings.edge_rmse_max_m
        + 0.25 * summary.observation_nrmse / settings.observation_nrmse_max
    )
    return summary.sort_values(
        ["accepted", "selection_score"], ascending=[False, True]
    ).reset_index(drop=True)


def _draw(axis, coordinates, reference, topology, normalizer, title):
    displacement = coordinates - reference
    intensity = np.mean(np.linalg.norm(displacement[topology], axis=2), axis=1)
    collection = LineCollection(
        coordinates[topology],
        cmap=CMAP,
        norm=normalizer,
        linewidth=0.38,
        alpha=0.86,
    )
    collection.set_array(intensity)
    axis.add_collection(collection)
    axis.autoscale_view()
    axis.set_aspect("equal")
    axis.set_axis_off()
    axis.set_facecolor(BG)
    axis.set_title(title, color=FG, fontsize=8)


def render_gallery(
    config_path: Path,
    summary: pd.DataFrame,
    candidate_results: dict[str, dict[str, np.ndarray]],
    node_ids: np.ndarray,
) -> tuple[Path, Path]:
    config = load_config(config_path)
    nodes, edges = load_osm_reference(config)
    reference = np.column_stack([nodes.geometry.x, nodes.geometry.y])
    lookup = {node: position for position, node in enumerate(node_ids)}
    topology = np.asarray(
        [
            (lookup[source], lookup[target])
            for source, target in zip(edges.source, edges.target, strict=True)
        ],
        dtype=int,
    )
    accepted = summary.loc[summary.accepted]
    if len(accepted) < 3:
        raise RuntimeError(
            f"Only {len(accepted)} candidates passed the pre-registered thresholds"
        )
    finalists = accepted.head(3)
    values = []
    for name in finalists.candidate:
        for weekday, hour in GALLERY_STATES:
            coordinates = candidate_results[name][f"{weekday}_{hour}"]
            displacement = coordinates - reference
            values.append(
                np.mean(np.linalg.norm(displacement[topology], axis=2), axis=1)
            )
    upper = max(float(np.quantile(np.concatenate(values), 0.98)), 1e-12)
    normalizer = Normalize(0, upper)
    output = config.output_dir / "calibration"
    output.mkdir(parents=True, exist_ok=True)
    figure, axes = plt.subplots(
        3, 4, figsize=(14, 15), facecolor=BG, constrained_layout=True
    )
    for row, candidate in finalists.reset_index(drop=True).iterrows():
        for column, (weekday, hour) in enumerate(GALLERY_STATES):
            _draw(
                axes[row, column],
                candidate_results[candidate.candidate][f"{weekday}_{hour}"],
                reference,
                topology,
                normalizer,
                (
                    f"{candidate.candidate}\n{DAY_NAMES[weekday]} {hour:02d}:00 | "
                    f"disp {candidate.displacement_rms_m:.0f} m | "
                    f"local {candidate.local_difference_rms_m:.1f} m"
                ),
            )
    figure.colorbar(
        plt.cm.ScalarMappable(norm=normalizer, cmap=CMAP),
        ax=axes,
        orientation="horizontal",
        fraction=0.02,
        pad=0.015,
        label="Edge displacement intensity (m)",
    )
    png = output / "finalist_gallery.png"
    figure.savefig(png, dpi=180, facecolor=BG, bbox_inches="tight")
    plt.close(figure)

    figure, axes = plt.subplots(
        1, 3, figsize=(12, 6), facecolor=BG, constrained_layout=True
    )

    def update(frame):
        weekday, hour = GALLERY_STATES[frame]
        for axis, (_, candidate) in zip(axes, finalists.iterrows(), strict=True):
            axis.clear()
            _draw(
                axis,
                candidate_results[candidate.candidate][f"{weekday}_{hour}"],
                reference,
                topology,
                normalizer,
                (
                    f"{candidate.candidate}\n{DAY_NAMES[weekday]} {hour:02d}:00 | "
                    f"disp {candidate.displacement_rms_m:.0f} m"
                ),
            )
        return []

    animation = FuncAnimation(figure, update, frames=4, interval=900, blit=False)
    gif = output / "finalist_gallery.gif"
    animation.save(gif, writer=PillowWriter(fps=1))
    plt.close(figure)
    finalists.to_csv(output / "finalists.csv", index=False)
    return png, gif


def run_calibration(config_path: Path) -> pd.DataFrame:
    config = load_config(config_path)
    observations_path = config.artifacts_dir / "sparse_node_observations.parquet"
    if not observations_path.is_file():
        raise FileNotFoundError("Prepare sparse observations before calibration")
    expected = (
        config.sparse.ratio_lower_quantile,
        config.sparse.ratio_upper_quantile,
    )
    observations = pd.read_parquet(
        observations_path, columns=["ratio_lower_bound", "ratio_upper_bound"]
    )
    actual = (
        float(observations.ratio_lower_bound.iloc[0]),
        float(observations.ratio_upper_bound.iloc[0]),
    )
    if not np.isfinite(actual).all():
        raise ValueError("Prepared observation clipping bounds are invalid")
    tasks = [
        (config_path, observations_path, candidate)
        for candidate in candidates(config.calibration)
    ]
    all_rows = []
    candidate_results = {}
    node_ids = None
    context = mp.get_context("spawn")
    with context.Pool(processes=1, maxtasksperchild=1) as pool:
        for position, (rows, gallery, fitted_nodes) in enumerate(
            pool.imap(_fit_candidate, tasks), start=1
        ):
            all_rows.extend(rows)
            candidate_results[rows[0]["candidate"]] = gallery
            node_ids = fitted_nodes if node_ids is None else node_ids
            print(f"Completed {position}/{len(tasks)} candidates", flush=True)
    detail = pd.DataFrame(all_rows)
    summary = _summary(detail, config.calibration)
    detail.to_csv(
        config.artifacts_dir / "sparse_lambda_calibration_detail.csv", index=False
    )
    summary.to_csv(config.artifacts_dir / "sparse_lambda_calibration.csv", index=False)
    png, gif = render_gallery(
        config_path, summary, candidate_results, np.asarray(node_ids)
    )
    metadata = {
        "fixed_observation_config": {
            "prior_count": config.sparse.prior_count,
            "quantiles": expected,
            "fitted_ratio_bounds": actual,
        },
        "states": [
            [day, hour] for day in range(7) for hour in config.calibration.hours
        ],
        "gallery": [str(png), str(gif)],
        "finalists": summary.loc[summary.accepted].head(3).candidate.tolist(),
    }
    (config.artifacts_dir / "sparse_calibration_manifest.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n"
    )
    print(summary.to_string(index=False))
    return summary


def main() -> None:
    run_calibration(Path(__file__).with_name("config.toml"))


if __name__ == "__main__":
    main()
