import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from shapely.geometry import LineString, MultiLineString, Point

from spatialdeform import SpatialDeformer
from spatialdeform._graph import (
    extract_graph,
    geometry_endpoints,
    prepare_working_edges,
    shortest_path_distances,
    symmetrize_directed,
)


def test_geometry_endpoints_can_define_topology(square_edges):
    edges = square_edges.drop(columns=["source", "target"])
    model = SpatialDeformer(source=None, target=None).fit(edges)

    assert len(model.node_ids_) == 4
    assert all(isinstance(node_id, tuple) for node_id in model.node_ids_)


def test_disconnected_network_has_actionable_error():
    edges = gpd.GeoDataFrame(
        {"travel_cost": [1.0, 1.0]},
        geometry=[LineString([(0, 0), (1, 0)]), LineString([(10, 0), (11, 0)])],
        crs="EPSG:3857",
    )
    with pytest.raises(ValueError, match="disconnected components"):
        SpatialDeformer(source=None, target=None).fit(edges)


@pytest.mark.parametrize(
    ("edges", "error", "message"),
    [
        (pd.DataFrame({"geometry": []}), TypeError, "GeoDataFrame"),
        (gpd.GeoDataFrame(geometry=[], crs="EPSG:3857"), ValueError, "at least one"),
        (
            gpd.GeoDataFrame(geometry=[None], crs="EPSG:3857"),
            ValueError,
            "non-empty",
        ),
        (
            gpd.GeoDataFrame(geometry=[Point(0, 0)], crs="EPSG:3857"),
            TypeError,
            "LineString",
        ),
    ],
)
def test_working_edge_input_validation(edges, error, message):
    with pytest.raises(error, match=message):
        prepare_working_edges(edges, auto_project=True)


def test_geographic_crs_can_be_required_to_be_preprojected(square_edges):
    geographic = square_edges.to_crs("EPSG:4326")
    with pytest.raises(ValueError, match="geographic CRS"):
        prepare_working_edges(geographic, auto_project=False)


@pytest.mark.parametrize("missing", [None, np.nan])
def test_missing_endpoint_identifier_is_rejected(square_edges, missing):
    edges = square_edges.copy()
    edges.loc[0, "source"] = missing
    with pytest.raises(ValueError, match="Missing source/target"):
        extract_graph(edges, source="source", target="target", node_precision=9)


def test_unhashable_endpoint_identifier_is_rejected(square_edges):
    edges = square_edges.copy()
    edges["source"] = edges["source"].astype(object)
    edges.at[0, "source"] = ["not", "hashable"]
    with pytest.raises(TypeError, match="hashable"):
        extract_graph(edges, source="source", target="target", node_precision=9)


def test_self_loop_is_rejected():
    edges = gpd.GeoDataFrame(
        {"source": ["a"], "target": ["a"]},
        geometry=[LineString([(0, 0), (1, 0)])],
        crs="EPSG:3857",
    )
    with pytest.raises(ValueError, match="Self-loop"):
        extract_graph(edges, source="source", target="target", node_precision=9)


def test_empty_multilinestring_has_no_endpoints():
    with pytest.raises(ValueError, match="at least one part"):
        geometry_endpoints(MultiLineString([]))


def test_parallel_edges_use_the_lowest_cost():
    distances = shortest_path_distances(
        3,
        np.array([[0, 1], [0, 1], [1, 2]]),
        np.array([5.0, 2.0, 3.0]),
        directed=False,
        directed_policy="mean",
    )
    assert distances[0, 2] == pytest.approx(5.0)


@pytest.mark.parametrize(
    ("policy", "expected"),
    [("mean", 3.0), ("min", 2.0), ("max", 4.0)],
)
def test_directed_distances_are_symmetrized(policy, expected):
    directed = np.array([[0.0, 2.0], [4.0, 0.0]])
    result = symmetrize_directed(directed, policy=policy)
    assert result[0, 1] == result[1, 0] == expected


def test_one_way_distance_is_retained_symmetrically():
    directed = np.array([[0.0, 2.0], [np.inf, 0.0]])
    result = symmetrize_directed(directed, policy="mean")
    assert result[0, 1] == result[1, 0] == 2.0


def test_invalid_directed_policy_and_unreachable_pairs_are_rejected():
    with pytest.raises(ValueError, match="directed_policy"):
        symmetrize_directed(np.eye(2), policy="median")

    edges = np.array([[0, 1], [2, 1]])
    with pytest.raises(ValueError, match="do not connect every pair"):
        shortest_path_distances(
            3,
            edges,
            np.ones(2),
            directed=True,
            directed_policy="mean",
        )
