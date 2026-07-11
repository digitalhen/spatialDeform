import geopandas as gpd
import numpy as np
import pytest
from shapely.geometry import LineString, MultiLineString
from sklearn.base import clone

from spatialdeform import SpatialDeformer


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


@pytest.mark.parametrize("costs", [[0, 1, 1, 1, 1], [1, np.nan, 1, 1, 1]])
def test_costs_must_be_positive_and_finite(costs):
    with pytest.raises(ValueError, match="positive finite"):
        SpatialDeformer().fit(square_edges(), y=costs)
