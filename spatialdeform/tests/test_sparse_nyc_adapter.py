import geopandas as gpd
import pandas as pd
from experiments.nyc_taxi_2016.sparse_network import (
    canonical_sparse_observations,
    filter_trips_to_boundary,
    regularize_observations_against_network,
    snap_trip_coordinates,
)
from shapely.geometry import LineString, Point, box


def test_boundary_filter_requires_both_trip_ends_inside():
    boundary = gpd.GeoDataFrame(
        geometry=[box(-74.1, 40.6, -73.8, 40.9)], crs="EPSG:4326"
    )
    trips = pd.DataFrame(
        {
            "pickup_longitude": [-74.0, -74.0, -75.0],
            "pickup_latitude": [40.7, 40.7, 40.7],
            "dropoff_longitude": [-73.9, -75.0, -73.9],
            "dropoff_latitude": [40.8, 40.8, 40.8],
        }
    )
    selected, audit = filter_trips_to_boundary(trips, boundary)
    assert selected.index.tolist() == [0]
    assert audit.loc[0, "pre_boundary_rows"] == 3
    assert audit.loc[0, "inside_boundary_rows"] == 1


def test_coordinate_snapping_and_reciprocal_hourly_aggregation():
    nodes = gpd.GeoDataFrame(
        {"node_id": [10, 20]},
        geometry=[Point(-74.0, 40.7), Point(-73.9, 40.8)],
        crs="EPSG:4326",
    )
    trips = pd.DataFrame(
        {
            "pickup_longitude": [-74.0, -73.9],
            "pickup_latitude": [40.7, 40.8],
            "dropoff_longitude": [-73.9, -74.0],
            "dropoff_latitude": [40.8, 40.7],
            "pickup_at": ["2016-01-04 08:10", "2016-01-04 08:20"],
            "duration_s": [10.0, 20.0],
        }
    )
    snapped, audit = snap_trip_coordinates(trips, nodes)
    observations = canonical_sparse_observations(snapped, metres_per_second=2.0)
    assert audit.loc[0, "coordinate_valid_rows"] == 2
    assert len(observations) == 1
    assert observations.loc[0, "value"] == 30.0
    assert observations.loc[0, "weight"] == 2


def test_sparse_observation_shrinkage_uses_network_baseline_and_count():
    nodes = gpd.GeoDataFrame(
        {"node_id": [10, 20, 30]},
        geometry=[Point(0, 0), Point(1, 0), Point(2, 0)],
        crs="EPSG:3857",
    )
    edges = gpd.GeoDataFrame(
        {
            "source": [10, 20],
            "target": [20, 30],
            "length": [1.0, 1.0],
        },
        geometry=[
            LineString([(0, 0), (1, 0)]),
            LineString([(1, 0), (2, 0)]),
        ],
        crs=nodes.crs,
    )
    observations = pd.DataFrame(
        {
            "weekday": [0],
            "hour": [8],
            "source": [10],
            "target": [30],
            "value": [4.0],
            "weight": [1],
        }
    )
    result = regularize_observations_against_network(
        observations,
        nodes,
        edges,
        prior_count=3.0,
        lower_quantile=0.0,
        upper_quantile=1.0,
    )
    assert result.loc[0, "baseline_distance"] == 2.0
    assert result.loc[0, "raw_ratio"] == 2.0
    assert result.loc[0, "shrinkage"] == 0.25
    assert result.loc[0, "value"] == 2.5
    assert result.loc[0, "weight"] == 0.25
    assert result.loc[0, "count"] == 1
