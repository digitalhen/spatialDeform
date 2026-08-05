import numpy as np
import pytest
from scipy.spatial.distance import cdist

from spatialdeform._backends import (
    _resolve_scale,
    embed_graph_distances,
    pair_weights,
    raw_stress,
)


def test_auto_scale_matches_least_squares_solution():
    graph = np.array([[0.0, 1.0], [1.0, 0.0]])
    geographic = np.array([[0.0, 3.0], [3.0, 0.0]])
    assert _resolve_scale("auto", graph, geographic) == pytest.approx(3.0)


def test_auto_scale_handles_zero_dissimilarities():
    zeros = np.zeros((2, 2))
    assert _resolve_scale("auto", zeros, zeros) == 1.0


@pytest.mark.parametrize("value", ["fit", 0.0, -1.0, np.inf])
def test_invalid_scale_is_rejected(value):
    matrix = np.ones((2, 2)) - np.eye(2)
    with pytest.raises(ValueError, match="scale"):
        _resolve_scale(value, matrix, matrix)


@pytest.mark.parametrize("method", ["uniform", "gaussian", "inverse"])
def test_pair_weight_methods_are_symmetric_with_zero_diagonal(method):
    geographic = np.array([[0.0, 1.0, 2.0], [1.0, 0.0, 1.0], [2.0, 1.0, 0.0]])
    weights = pair_weights(geographic, method=method, bandwidth=None)

    assert np.allclose(weights, weights.T)
    assert np.all(np.diag(weights) == 0)
    assert np.all(weights[np.triu_indices(3, 1)] > 0)


def test_pair_weights_validate_method_and_bandwidth():
    matrix = np.ones((2, 2)) - np.eye(2)
    with pytest.raises(ValueError, match="spatial_weight"):
        pair_weights(matrix, method="local", bandwidth=None)
    with pytest.raises(ValueError, match="spatial_bandwidth"):
        pair_weights(matrix, method="gaussian", bandwidth=0)


def test_embedding_validates_dimensions_and_backend():
    graph = np.ones((3, 3)) - np.eye(3)
    geographic = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    options = dict(
        scale=1.0,
        geo_weight=0.1,
        spatial_weight="uniform",
        spatial_bandwidth=None,
        max_iter=5,
        tol=1e-6,
    )
    with pytest.raises(ValueError, match="n_components=2"):
        embed_graph_distances(
            graph, geographic, backend="mds", n_components=3, **options
        )
    with pytest.raises(ValueError, match="backend"):
        embed_graph_distances(
            graph, geographic, backend="pca", n_components=2, **options
        )


def test_raw_stress_is_zero_when_coordinates_match_target_distances():
    coordinates = np.array([[0.0, 0.0], [3.0, 4.0]])
    target = cdist(coordinates, coordinates)
    weights = np.ones_like(target)
    assert raw_stress(coordinates, target, weights) == pytest.approx(0.0)
