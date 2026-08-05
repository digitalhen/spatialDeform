import geopandas as gpd
import numpy as np
import pytest
from scipy.spatial.distance import pdist
from shapely.geometry import LineString
from sklearn.base import clone
from sklearn.exceptions import NotFittedError

from spatialdeform import SpatialDeformer


@pytest.mark.parametrize("backend", ["mds", "isomap"])
def test_fit_transform_preserves_schema_crs_and_diagnostics(square_edges, backend):
    model = SpatialDeformer(backend=backend, geo_weight=0.05, max_iter=200)
    result = model.fit_transform(square_edges)

    assert isinstance(result, gpd.GeoDataFrame)
    assert result.crs == square_edges.crs
    assert list(result.columns) == list(square_edges.columns)
    assert list(result["label"]) == list(square_edges["label"])
    assert model.embedding_.shape == (4, 2)
    assert np.isfinite(model.embedding_).all()
    assert model.scale_ > 0
    assert model.normalized_stress_ >= 0
    assert model.n_edges_in_ == model.n_edges_used_ == len(square_edges)
    assert model.score() == pytest.approx(-model.normalized_stress_)
    assert model.get_nodes().crs == square_edges.crs


def test_costs_can_be_passed_as_y_and_estimator_is_clonable(square_edges):
    configured = SpatialDeformer(cost="missing", spatial_weight="gaussian")
    fitted = clone(configured).fit(square_edges, y=square_edges["travel_cost"])

    assert fitted.get_params()["cost"] == "missing"
    assert np.isfinite(fitted.score(square_edges, y=square_edges["travel_cost"]))


def test_shared_scale_makes_uniform_slowdown_proportional(square_edges):
    reference = SpatialDeformer(geo_weight=0.0, tol=1e-9).fit(square_edges)
    slowdown = 1.5
    slower = SpatialDeformer(scale=reference.scale_, geo_weight=0.0, tol=1e-9).fit(
        square_edges, y=square_edges["travel_cost"] * slowdown
    )

    reference_distances = pdist(reference.embedding_)
    slower_distances = pdist(slower.embedding_)
    ratio = np.median(slower_distances / reference_distances)

    assert ratio == pytest.approx(slowdown, rel=0.03)


def test_geographic_crs_is_projected_and_restored(square_edges):
    edges = square_edges.set_crs("EPSG:4326", allow_override=True)
    edges.geometry = edges.geometry.map(
        lambda line: LineString(
            [(-0.13 + x * 0.01, 51.50 + y * 0.01) for x, y in line.coords]
        )
    )
    model = SpatialDeformer().fit(edges)

    assert model.working_crs_ != edges.crs
    assert model.transform(edges).crs == edges.crs
    assert model.get_nodes(crs=model.working_crs_).crs == model.working_crs_


@pytest.mark.parametrize("method", ["transform", "get_nodes", "score"])
def test_fitted_state_is_required(square_edges, method):
    model = SpatialDeformer()
    with pytest.raises(NotFittedError):
        if method == "transform":
            model.transform(square_edges)
        else:
            getattr(model, method)()


def test_transform_rejects_crs_when_fit_had_none(square_edges):
    unreferenced = square_edges.set_crs(None, allow_override=True)
    model = SpatialDeformer().fit(unreferenced)

    with pytest.raises(ValueError, match="fitted data did not"):
        model.transform(square_edges)


def test_transform_requires_crs_when_fit_had_one(square_edges):
    model = SpatialDeformer().fit(square_edges)
    unreferenced = square_edges.set_crs(None, allow_override=True)

    with pytest.raises(ValueError, match="fitted data had one"):
        model.transform(unreferenced)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"backend": "pca"}, "backend"),
        ({"missing_cost": "guess"}, "missing_cost"),
        ({"fallback_speed": 0}, "fallback_speed"),
        ({"geo_weight": -1}, "geo_weight"),
        ({"spatial_weight": "near"}, "spatial_weight"),
        ({"directed_policy": "first"}, "directed_policy"),
        ({"max_iter": 0}, "max_iter"),
        ({"tol": -1}, "tol"),
        ({"node_precision": -1}, "node_precision"),
        ({"n_components": 3}, "n_components"),
        ({"scale": 0}, "scale"),
    ],
)
def test_invalid_hyperparameters_fail_with_actionable_errors(
    square_edges, kwargs, message
):
    with pytest.raises(ValueError, match=message):
        SpatialDeformer(**kwargs).fit(square_edges)


def test_missing_cost_column_and_wrong_y_length_are_rejected(square_edges):
    with pytest.raises(ValueError, match="Cost column"):
        SpatialDeformer(cost="missing").fit(square_edges)
    with pytest.raises(ValueError, match="Expected 5 travel costs"):
        SpatialDeformer().fit(square_edges, y=[1.0])
