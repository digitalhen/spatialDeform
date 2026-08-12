from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from experiments.nyc_taxi_2016 import run_experiment
from experiments.nyc_taxi_2016.config import ExperimentConfig
from experiments.nyc_taxi_2016.manifest import (
    finalize_render_manifest,
    validate_fit_manifest,
    validate_run_manifest,
    write_fit_manifest,
)
from experiments.nyc_taxi_2016.render_sparse_comparisons import (
    _edge_displacement_distance,
    _edge_length_change_percent,
    _sample_vector_nodes,
)
from experiments.nyc_taxi_2016.render_sparse_results import (
    _edge_endpoint_median,
    _incident_node_median_trip_minutes,
)


def experiment_config(tmp_path: Path) -> ExperimentConfig:
    data = tmp_path / "data"
    artifacts = tmp_path / "output" / "artifacts"
    data.mkdir()
    artifacts.mkdir(parents=True)
    (tmp_path / "output" / "sparse_analysis").mkdir()
    boundary = data / "boundary.geojson"
    graph = data / "graph.graphml"
    boundary.write_text("boundary")
    graph.write_text("graph")
    pd.DataFrame({"value": [1]}).to_parquet(
        artifacts / "sparse_node_observations.parquet"
    )
    return ExperimentConfig(
        root=tmp_path,
        data_dir=data,
        output_dir=tmp_path / "output",
        artifacts_dir=artifacts,
        boundary_file=boundary,
        osm_graph_file=graph,
    )


def test_run_manifest_rejects_changed_configuration(tmp_path):
    config = experiment_config(tmp_path)
    coordinates = config.artifacts_dir / "coordinates.npz"
    diagnostics = config.artifacts_dir / "diagnostics.csv"
    coordinates.write_bytes(b"coordinates")
    diagnostics.write_text("state,stress\n0,1\n")
    write_fit_manifest(
        config,
        node_count=3,
        edge_count=2,
        state_count=1,
        output_paths=[coordinates, diagnostics],
    )
    assert validate_fit_manifest(config)["graph"]["nodes"] == 3
    changed = replace(
        config,
        sparse=replace(config.sparse, displacement_smooth_weight=9.0),
    )
    with pytest.raises(RuntimeError, match="do not match"):
        validate_fit_manifest(changed)


def test_run_manifest_rejects_modified_render_output(tmp_path):
    config = experiment_config(tmp_path)
    coordinates = config.artifacts_dir / "coordinates.npz"
    diagnostics = config.artifacts_dir / "diagnostics.csv"
    figure = config.output_dir / "sparse_analysis" / "figure.png"
    coordinates.write_bytes(b"coordinates")
    diagnostics.write_text("state,stress\n0,1\n")
    figure.write_bytes(b"figure")
    write_fit_manifest(
        config,
        node_count=3,
        edge_count=2,
        state_count=1,
        output_paths=[coordinates, diagnostics],
    )
    finalize_render_manifest(config, [figure])
    # Identical reruns reuse the content-addressed immutable record.
    finalize_render_manifest(config, [figure])
    assert "figure.png" in validate_run_manifest(config)["render_outputs"]
    figure.write_bytes(b"changed")
    with pytest.raises(RuntimeError, match="Rendered output"):
        validate_run_manifest(config)


def test_all_stage_dispatches_prepare_fit_and_both_renderers(tmp_path, monkeypatch):
    config = experiment_config(tmp_path)
    events = []
    monkeypatch.setattr(run_experiment, "load_config", lambda _: config)
    monkeypatch.setattr(
        run_experiment,
        "prepare_observations",
        lambda input_csv, loaded: events.append(("prepare", input_csv, loaded)),
    )
    monkeypatch.setattr(
        run_experiment,
        "fit_all_states",
        lambda config_path: events.append(("fit", config_path)),
    )
    monkeypatch.setattr(
        run_experiment,
        "render_results",
        lambda config_path: events.append(("render-results", config_path)),
    )
    monkeypatch.setattr(
        run_experiment,
        "render_comparisons",
        lambda config_path: events.append(("render-comparisons", config_path)),
    )
    monkeypatch.setattr(
        run_experiment,
        "finalize_render_manifest",
        lambda loaded, paths: events.append(("manifest", loaded, paths)),
    )
    config_path = tmp_path / "config.toml"
    input_csv = tmp_path / "train.csv"
    run_experiment.run_stage("all", config_path=config_path, input_csv=input_csv)
    assert [event[0] for event in events] == [
        "prepare",
        "fit",
        "render-results",
        "render-comparisons",
        "manifest",
    ]


def test_edge_colour_measures_mean_endpoint_displacement():
    displacement = np.array([[3.0, 4.0], [0.0, 0.0], [0.0, 12.0]])
    topology = np.array([[0, 1], [1, 2]])
    np.testing.assert_allclose(
        _edge_displacement_distance(displacement, topology), [2.5, 6.0]
    )


def test_pca_edge_colour_is_signed_relative_length_change():
    reference = np.array([[0.0, 0.0], [10.0, 0.0], [20.0, 0.0]])
    coordinates = np.array([[0.0, 0.0], [8.0, 0.0], [22.0, 0.0]])
    topology = np.array([[0, 1], [1, 2]])
    np.testing.assert_allclose(
        _edge_length_change_percent(coordinates, reference, topology),
        [-20.0, 40.0],
    )


def test_original_network_colour_aggregates_incident_od_medians():
    observations = pd.DataFrame(
        {
            "source": [1, 1, 2],
            "target": [2, 3, 3],
            "raw_value": [600.0, 1_200.0, 1_800.0],
        }
    )
    node_values = _incident_node_median_trip_minutes(
        observations, np.array([1, 2, 3, 4, 5])
    )
    np.testing.assert_allclose(node_values[:3], [15.0, 20.0, 25.0])
    assert np.isnan(node_values[3:]).all()
    edge_values = _edge_endpoint_median(node_values, np.array([[0, 1], [2, 3], [3, 4]]))
    np.testing.assert_allclose(edge_values[:2], [17.5, 25.0])
    assert np.isnan(edge_values[2])


def test_vector_animation_samples_at_most_one_node_per_grid_cell():
    reference = np.array([[0.0, 0.0], [0.1, 0.1], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    sampled = _sample_vector_nodes(reference, x_cells=2, y_cells=2)
    assert len(sampled) == 4
    assert len(np.unique(sampled)) == 4
    assert set(sampled).issubset(range(len(reference)))
