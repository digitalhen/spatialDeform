import numpy as np
import pytest

from spatialdeform import spatial_smacof


def test_vector_anchors_and_temporal_reference_are_supported():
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
    }

    fast, _ = spatial_smacof(target, geographic, **options)
    dense, _ = spatial_smacof(
        target, geographic, pair_weights=np.ones_like(target), **options
    )

    assert np.allclose(fast, dense, rtol=1e-10, atol=1e-10)


def test_solver_can_stop_early():
    geographic = np.array([[0.0, 0.0], [1.0, 0.0]])
    target = np.array([[0.0, 1.0], [1.0, 0.0]])
    result, n_iter = spatial_smacof(target, geographic, tol=1e-12, max_iter=20)

    assert np.allclose(result, geographic)
    assert n_iter == 1


@pytest.mark.parametrize(
    ("dissimilarities", "reference", "kwargs", "message"),
    [
        (np.ones(3), np.zeros((3, 2)), {}, "square matrix"),
        (np.zeros((3, 3)), np.zeros((2, 2)), {}, "reference_coordinates"),
        (
            np.array([[0.0, np.nan], [np.nan, 0.0]]),
            np.zeros((2, 2)),
            {},
            "finite and non-negative",
        ),
        (
            np.array([[0.0, -1.0], [-1.0, 0.0]]),
            np.zeros((2, 2)),
            {},
            "finite and non-negative",
        ),
        (
            np.zeros((2, 2)),
            np.zeros((2, 2)),
            {"pair_weights": np.ones((3, 3))},
            "pair_weights",
        ),
        (
            np.zeros((2, 2)),
            np.zeros((2, 2)),
            {"pair_weights": [[0, -1], [-1, 0]]},
            "pair_weights",
        ),
        (
            np.zeros((2, 2)),
            np.zeros((2, 2)),
            {"coordinate_weights": [1]},
            "coordinate_weights",
        ),
        (
            np.zeros((2, 2)),
            np.zeros((2, 2)),
            {"coordinate_weights": -1},
            "coordinate_weights",
        ),
        (
            np.zeros((2, 2)),
            np.zeros((2, 2)),
            {"temporal_weight": -1},
            "temporal_weight",
        ),
        (np.zeros((2, 2)), np.zeros((2, 2)), {"max_iter": 0}, "max_iter"),
        (np.zeros((2, 2)), np.zeros((2, 2)), {"tol": -1}, "tol"),
        (
            np.zeros((2, 2)),
            np.zeros((2, 2)),
            {"previous_coordinates": np.zeros((3, 2))},
            "previous_coordinates",
        ),
        (np.zeros((2, 2)), np.zeros((2, 2)), {"init": np.zeros((3, 2))}, "init"),
    ],
)
def test_solver_validates_inputs(dissimilarities, reference, kwargs, message):
    with pytest.raises(ValueError, match=message):
        spatial_smacof(dissimilarities, reference, **kwargs)
