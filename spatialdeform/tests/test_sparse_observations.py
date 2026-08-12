import geopandas as gpd
import numpy as np
import pandas as pd
from shapely.geometry import LineString, Point

from spatialdeform import SpatialDeformer


def test_sparse_observations_deform_all_nodes_without_dense_metric():
    nodes = gpd.GeoDataFrame(
        {"node_id": [0, 1, 2]},
        geometry=[Point(0, 0), Point(1, 0), Point(2, 0)],
        crs="EPSG:3857",
    )
    edges = gpd.GeoDataFrame(
        {"source": [0, 1], "target": [1, 2], "length": [1.0, 1.0]},
        geometry=[LineString([(0, 0), (1, 0)]), LineString([(1, 0), (2, 0)])],
        crs=nodes.crs,
    )
    observations = pd.DataFrame(
        {"source": [0], "target": [2], "value": [5.0], "weight": [10.0]}
    )
    fitted = SpatialDeformer(geo_weight=0.01, max_iter=100).fit_sparse(
        nodes, edges, observations
    )
    assert len(fitted.get_nodes()) == 3
    assert fitted.n_observations_ == 1
    assert not hasattr(fitted, "graph_distances_")
    assert np.linalg.norm(fitted.embedding_[0] - fitted.embedding_[2]) > 2.0


def test_displacement_laplacian_reduces_local_motion_differences():
    nodes = gpd.GeoDataFrame(
        {"node_id": [0, 1, 2, 3]},
        geometry=[Point(0, 0), Point(1, 0), Point(2, 0), Point(3, 0)],
        crs="EPSG:3857",
    )
    edges = gpd.GeoDataFrame(
        {
            "source": [0, 1, 2],
            "target": [1, 2, 3],
            "length": [1.0, 1.0, 1.0],
        },
        geometry=[
            LineString([(0, 0), (1, 0)]),
            LineString([(1, 0), (2, 0)]),
            LineString([(2, 0), (3, 0)]),
        ],
        crs=nodes.crs,
    )
    observations = pd.DataFrame(
        {"source": [0], "target": [3], "value": [8.0], "weight": [10.0]}
    )
    unsmoothed = SpatialDeformer(geo_weight=0.1, max_iter=200).fit_sparse(
        nodes, edges, observations, displacement_smooth_weight=0.0
    )
    smoothed = SpatialDeformer(geo_weight=0.1, max_iter=200).fit_sparse(
        nodes, edges, observations, displacement_smooth_weight=20.0
    )

    def local_roughness(model):
        displacement = model.embedding_ - model.geographic_coordinates_
        return np.mean(np.linalg.norm(np.diff(displacement, axis=0), axis=1))

    assert local_roughness(smoothed) < local_roughness(unsmoothed)
    assert smoothed.displacement_smooth_weight_ == 20.0
