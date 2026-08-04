import geopandas as gpd
import numpy as np
import pytest
from shapely.geometry import LineString
from sklearn.base import clone

from spatialdeform import SpatialDeformer


@pytest.mark.parametrize("costs", [[0, 1, 1, 1, 1], [-1, 1, 1, 1, 1]])
def test_resolved_costs_must_be_positive(square_edges, costs):
    with pytest.raises(ValueError, match="positive finite"):
        SpatialDeformer().fit(square_edges, y=costs)


def test_missing_cost_defaults_to_actionable_error(square_edges):
    with pytest.raises(ValueError, match="Missing travel costs.*missing_cost"):
        SpatialDeformer().fit(square_edges, y=[1, np.nan, 1, 1, 1])


def test_missing_cost_drop_excludes_fit_edge_but_transforms_all_rows(square_edges):
    costs = square_edges["travel_cost"].to_numpy(copy=True)
    costs[4] = np.nan
    model = SpatialDeformer(missing_cost="drop").fit(square_edges, y=costs)

    assert model.dropped_edges_ == [4]
    assert model.imputed_edges_ == []
    assert model.edge_mask_.tolist() == [True, True, True, True, False]
    assert model.n_edges_used_ == 4
    assert len(model.transform(square_edges)) == len(square_edges)


def test_missing_cost_length_uses_working_geometry_and_speed(square_edges):
    costs = square_edges["travel_cost"].to_numpy(copy=True)
    costs[4] = np.nan
    model = SpatialDeformer(missing_cost="length", fallback_speed=2.0).fit(
        square_edges, y=costs
    )

    assert model.imputed_edges_ == [4]
    assert model.costs_[4] == pytest.approx(square_edges.geometry.iloc[4].length / 2)


def test_missing_cost_neighbor_averages_observed_first_order_edges(square_edges):
    costs = np.array([1.0, np.nan, 3.0, 4.0, 5.0])
    model = SpatialDeformer(missing_cost="neighbor").fit(square_edges, y=costs)

    assert model.imputed_edges_ == [1]
    assert model.costs_.tolist() == [1.0, 3.0, 3.0, 4.0, 5.0]


def test_missing_cost_callable_is_clonable_and_audited(square_edges):
    def fill_with_ten(_edges, values):
        return np.where(np.isfinite(values), values, 10.0)

    configured = SpatialDeformer(missing_cost=fill_with_ten)
    model = clone(configured).fit(square_edges, y=[1, np.nan, 1, 1, 1])

    assert model.imputed_edges_ == [1]
    assert model.costs_[1] == 10.0
    assert model.get_params()["missing_cost"] is fill_with_ten


def test_neighbor_imputation_requires_a_finite_reference(square_edges):
    with pytest.raises(ValueError, match="at least one finite"):
        SpatialDeformer(missing_cost="neighbor").fit(square_edges, y=np.full(5, np.nan))


def test_neighbor_imputation_requires_an_observed_adjacent_edge():
    edges = gpd.GeoDataFrame(
        {"source": ["a", "c"], "target": ["b", "d"]},
        geometry=[LineString([(0, 0), (1, 0)]), LineString([(3, 0), (4, 0)])],
        crs="EPSG:3857",
    )
    with pytest.raises(ValueError, match="No observed first-order edge"):
        SpatialDeformer(missing_cost="neighbor").fit(edges, y=[np.nan, 1.0])


def test_callable_shape_and_unresolved_values_are_validated(square_edges):
    with pytest.raises(ValueError, match="one cost per input edge"):
        SpatialDeformer(missing_cost=lambda _edges, _values: [1.0]).fit(
            square_edges, y=[1, np.nan, 1, 1, 1]
        )
    with pytest.raises(ValueError, match="positive finite"):
        SpatialDeformer(missing_cost=lambda _edges, values: values).fit(
            square_edges, y=[1, np.nan, 1, 1, 1]
        )


def test_dropping_every_edge_is_rejected(square_edges):
    with pytest.raises(ValueError, match="removed every edge"):
        SpatialDeformer(missing_cost="drop").fit(
            square_edges, y=np.full(len(square_edges), np.nan)
        )
