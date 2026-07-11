import geopandas as gpd
import numpy as np
import pytest
from shapely.geometry import LineString, MultiLineString
from sklearn.base import clone

from spatialdeform import SpatialDeformer, rust_available, spatial_smacof


def square_edges(*, crs="EPSG:3857"):
    return gpd.GeoDataFrame(
        {
            "source": ["a", "b", "c", "d", "a"],
            "target": ["b", "c", "d", "a", "c"],
            "travel_cost": [1.0, 4.0, 1.0, 1.0, np.sqrt(2.0)],
            "label": ["ab", "bc", "cd", "da", "ac"],
        },
        geometry=[
            LineString([(0, 0), (0.5, 0.1), (1, 0)]),
            LineString([(1, 0), (1, 1)]),
            LineString([(1, 1), (0, 1)]),
            LineString([(0, 1), (0, 0)]),
            LineString([(0, 0), (1, 1)]),
        ],
        crs=crs,
    )


@pytest.mark.parametrize("backend", ["mds", "isomap"])
def test_fit_transform_preserves_geodataframe_schema_and_crs(backend):
    edges = square_edges()
    model = SpatialDeformer(backend=backend, geo_weight=0.05, max_iter=200)
    result = model.fit_transform(edges)

    assert isinstance(result, gpd.GeoDataFrame)
    assert result.crs == edges.crs
    assert list(result.columns) == list(edges.columns)
    assert list(result["label"]) == list(edges["label"])
    assert model.embedding_.shape == (4, 2)
    assert np.isfinite(model.embedding_).all()
    assert model.scale_ > 0
    assert model.normalized_stress_ >= 0
    assert model.get_nodes().crs == edges.crs


def test_geometry_endpoints_land_exactly_on_fitted_nodes():
    edges = square_edges()
    model = SpatialDeformer(geo_weight=0.05).fit(edges)
    result = model.transform(edges)
    nodes = model.get_nodes().set_index("node_id")

    for _, edge in result.iterrows():
        start = edge.geometry.coords[0]
        end = edge.geometry.coords[-1]
        assert np.allclose(start, nodes.loc[edge.source].geometry.coords[0])
        assert np.allclose(end, nodes.loc[edge.target].geometry.coords[0])


def test_interior_vertices_receive_smooth_displacement():
    edges = square_edges()
    model = SpatialDeformer(geo_weight=0.01).fit(edges)
    transformed = model.transform(edges)
    original_middle = np.asarray(edges.geometry.iloc[0].coords)[1]
    warped_middle = np.asarray(transformed.geometry.iloc[0].coords)[1]
    assert not np.allclose(original_middle, warped_middle)


def test_geometry_endpoints_can_define_topology():
    edges = square_edges().drop(columns=["source", "target"])
    model = SpatialDeformer(source=None, target=None).fit(edges)
    assert len(model.node_ids_) == 4
    assert all(isinstance(node_id, tuple) for node_id in model.node_ids_)


def test_costs_can_be_passed_as_y_and_estimator_can_be_cloned():
    edges = square_edges()
    model = SpatialDeformer(cost="missing", spatial_weight="gaussian")
    fitted = clone(model).fit(edges, y=edges["travel_cost"])
    assert fitted.get_params()["cost"] == "missing"
    assert np.isfinite(fitted.score())


def test_fixed_scale_retains_global_expansion_between_scenarios():
    edges = square_edges()
    reference = SpatialDeformer(geo_weight=0.01).fit(edges)
    slow_costs = edges["travel_cost"].to_numpy() * 1.8
    slow = SpatialDeformer(scale=reference.scale_, geo_weight=0.01).fit(
        edges, y=slow_costs
    )

    def radius(coordinates):
        return np.linalg.norm(coordinates - coordinates.mean(axis=0), axis=1).mean()

    assert radius(slow.embedding_) > radius(reference.embedding_)


def test_geographic_crs_is_projected_and_restored():
    edges = square_edges().set_crs("EPSG:4326", allow_override=True)
    edges.geometry = edges.geometry.map(
        lambda line: LineString(
            [(-0.13 + x * 0.01, 51.50 + y * 0.01) for x, y in line.coords]
        )
    )
    model = SpatialDeformer().fit(edges)
    result = model.transform(edges)
    assert model.working_crs_ != edges.crs
    assert result.crs == edges.crs


def test_multilinestring_vertices_are_supported():
    edges = square_edges()
    edges.at[0, "geometry"] = MultiLineString(
        [[(0, 0), (0.5, 0.1)], [(0.5, 0.1), (1, 0)]]
    )
    result = SpatialDeformer().fit_transform(edges)
    assert result.geometry.iloc[0].geom_type == "MultiLineString"


def test_disconnected_network_has_actionable_error():
    edges = gpd.GeoDataFrame(
        {"travel_cost": [1.0, 1.0]},
        geometry=[LineString([(0, 0), (1, 0)]), LineString([(10, 0), (11, 0)])],
        crs="EPSG:3857",
    )
    with pytest.raises(ValueError, match="disconnected components"):
        SpatialDeformer(source=None, target=None).fit(edges)


@pytest.mark.parametrize("costs", [[0, 1, 1, 1, 1], [-1, 1, 1, 1, 1]])
def test_resolved_costs_must_be_positive(costs):
    with pytest.raises(ValueError, match="positive finite"):
        SpatialDeformer().fit(square_edges(), y=costs)


def test_missing_cost_defaults_to_actionable_error():
    with pytest.raises(ValueError, match="Missing travel costs.*missing_cost"):
        SpatialDeformer().fit(square_edges(), y=[1, np.nan, 1, 1, 1])


def test_missing_cost_drop_excludes_fit_edge_but_transforms_all_rows():
    edges = square_edges()
    costs = edges["travel_cost"].to_numpy(copy=True)
    costs[4] = np.nan
    model = SpatialDeformer(missing_cost="drop").fit(edges, y=costs)

    assert model.dropped_edges_ == [4]
    assert model.imputed_edges_ == []
    assert model.n_edges_in_ == 5
    assert model.n_edges_used_ == 4
    assert model.edge_mask_.tolist() == [True, True, True, True, False]
    assert len(model.transform(edges)) == len(edges)


def test_missing_cost_length_uses_working_geometry_and_speed():
    edges = square_edges()
    costs = edges["travel_cost"].to_numpy(copy=True)
    costs[4] = np.nan
    model = SpatialDeformer(missing_cost="length", fallback_speed=2.0).fit(
        edges, y=costs
    )

    assert model.imputed_edges_ == [4]
    assert model.dropped_edges_ == []
    assert model.costs_[4] == pytest.approx(edges.geometry.iloc[4].length / 2.0)


def test_missing_cost_median_supports_groups_and_global_fallback():
    edges = square_edges()
    edges["road_class"] = ["local", "local", "local", "local", "express"]
    costs = np.array([1.0, np.nan, 3.0, np.nan, np.nan])
    model = SpatialDeformer(missing_cost="median", impute_by="road_class").fit(
        edges, y=costs
    )

    assert model.imputed_edges_ == [1, 3, 4]
    assert model.costs_.tolist() == [1.0, 2.0, 3.0, 2.0, 2.0]


def test_missing_cost_callable_is_clonable_and_audited():
    edges = square_edges()

    def fill_with_ten(_edges, values):
        return np.where(np.isfinite(values), values, 10.0)

    configured = SpatialDeformer(missing_cost=fill_with_ten)
    model = clone(configured).fit(edges, y=[1, np.nan, 1, 1, 1])

    assert model.imputed_edges_ == [1]
    assert model.costs_[1] == 10.0
    assert model.get_params()["missing_cost"] is fill_with_ten


def test_missing_cost_median_requires_a_finite_reference():
    with pytest.raises(ValueError, match="at least one finite"):
        SpatialDeformer(missing_cost="median").fit(square_edges(), y=np.full(5, np.nan))


def test_missing_cost_group_column_and_callable_shape_are_validated():
    edges = square_edges()
    with pytest.raises(ValueError, match="group column"):
        SpatialDeformer(missing_cost="median", impute_by="missing").fit(
            edges, y=[1, np.nan, 1, 1, 1]
        )

    with pytest.raises(ValueError, match="one cost per input edge"):
        SpatialDeformer(missing_cost=lambda _edges, _values: [1.0]).fit(
            edges, y=[1, np.nan, 1, 1, 1]
        )


def test_spatial_smacof_supports_vector_anchors_and_temporal_reference():
    delta = np.array([[0.0, 2.0], [2.0, 0.0]])
    geographic = np.array([[0.0, 0.0], [1.0, 0.0]])
    previous = np.array([[0.0, 0.0], [1.5, 0.0]])

    result, n_iter = spatial_smacof(
        delta,
        geographic,
        coordinate_weights=np.array([10.0, 0.1]),
        previous_coordinates=previous,
        temporal_weight=2.0,
        max_iter=20,
        tol=None,
    )

    assert result.shape == (2, 2)
    assert np.isfinite(result).all()
    assert n_iter == 20
    assert np.linalg.norm(result[0] - geographic[0]) < np.linalg.norm(
        result[1] - geographic[1]
    )


@pytest.mark.skipif(
    not rust_available(), reason="optional Rust extension not installed"
)
def test_rust_smacof_matches_python_backend():
    rng = np.random.default_rng(42)
    geographic = rng.normal(size=(40, 2))
    base = np.linalg.norm(
        geographic[:, np.newaxis, :] - geographic[np.newaxis, :, :], axis=2
    )
    target = base * 1.3
    weights = np.exp(-0.05 * base**2)
    options = {
        "pair_weights": weights,
        "coordinate_weights": np.full(40, 0.2),
        "max_iter": 20,
        "tol": None,
    }

    python_result, python_iterations = spatial_smacof(
        target, geographic, backend="python", **options
    )
    rust_result, rust_iterations = spatial_smacof(
        target, geographic, backend="rust", **options
    )

    assert python_iterations == rust_iterations == 20
    assert np.allclose(rust_result, python_result, rtol=1e-11, atol=1e-11)


def test_uniform_fast_path_matches_explicit_dense_weights():
    rng = np.random.default_rng(8)
    geographic = rng.normal(size=(12, 2))
    target = np.linalg.norm(
        geographic[:, np.newaxis, :] - geographic[np.newaxis, :, :], axis=2
    )
    options = {
        "coordinate_weights": np.linspace(0.1, 0.4, len(geographic)),
        "max_iter": 15,
        "tol": None,
        "backend": "python",
    }

    fast, _ = spatial_smacof(target, geographic, **options)
    dense, _ = spatial_smacof(
        target, geographic, pair_weights=np.ones_like(target), **options
    )

    assert np.allclose(fast, dense, rtol=1e-10, atol=1e-10)


@pytest.mark.skipif(
    not rust_available(), reason="optional Rust extension not installed"
)
def test_rust_uniform_fast_path_matches_python():
    rng = np.random.default_rng(18)
    geographic = rng.normal(size=(50, 2))
    target = (
        np.linalg.norm(
            geographic[:, np.newaxis, :] - geographic[np.newaxis, :, :], axis=2
        )
        * 1.2
    )
    options = {
        "coordinate_weights": 0.1,
        "max_iter": 20,
        "tol": None,
    }

    python_result, _ = spatial_smacof(target, geographic, backend="python", **options)
    rust_result, _ = spatial_smacof(target, geographic, backend="rust", **options)

    assert np.allclose(rust_result, python_result, rtol=1e-10, atol=1e-10)
