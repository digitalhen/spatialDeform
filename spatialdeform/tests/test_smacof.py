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


def _procrustes_scale(embedding, reference):
    centered = embedding - embedding.mean(axis=0)
    ref_centered = reference - reference.mean(axis=0)
    return float((centered * ref_centered).sum() / (ref_centered * ref_centered).sum())


def test_similarity_anchor_frees_uniform_inflation_dense():
    # A network that wants to be a uniformly larger copy of its geography.
    rng = np.random.default_rng(3)
    reference = rng.normal(size=(15, 2))
    inflation = 1.4
    target = inflation * np.linalg.norm(
        reference[:, np.newaxis, :] - reference[np.newaxis, :, :], axis=2
    )

    rigid, _ = spatial_smacof(
        target, reference, coordinate_weights=5.0,
        anchor="rigid", max_iter=1000, tol=1e-12,
    )
    similar, _ = spatial_smacof(
        target, reference, coordinate_weights=5.0,
        anchor="similarity", max_iter=1000, tol=1e-12,
    )

    # similarity is free to inflate to the exact scale the costs imply...
    assert _procrustes_scale(similar, reference) == pytest.approx(inflation, rel=1e-3)
    # ...and reproduces the target distances almost perfectly, because a
    # uniformly scaled copy of the reference fits them exactly.
    fitted = np.linalg.norm(
        similar[:, None, :] - similar[None, :, :], axis=2
    )
    assert np.abs(fitted - target).max() < 1e-3 * target.max()
    # the rigid anchor drags the whole map back below the true scale.
    assert _procrustes_scale(rigid, reference) < inflation - 0.05


def test_similarity_anchor_frees_uniform_inflation_sparse():
    from spatialdeform._smacof import sparse_spatial_smacof

    rng = np.random.default_rng(4)
    reference = rng.normal(size=(12, 2))
    iu = np.triu_indices(len(reference), 1)
    pairs = np.column_stack(iu)
    inflation = 1.3
    values = inflation * np.linalg.norm(reference[iu[0]] - reference[iu[1]], axis=1)

    rigid, _, _ = sparse_spatial_smacof(
        len(reference), pairs, values, reference,
        coordinate_weight=3.0, anchor="rigid", max_iter=1000, tol=1e-12,
    )
    similar, _, _ = sparse_spatial_smacof(
        len(reference), pairs, values, reference,
        coordinate_weight=3.0, anchor="similarity", max_iter=1000, tol=1e-12,
    )

    assert _procrustes_scale(similar, reference) == pytest.approx(inflation, rel=1e-3)
    assert _procrustes_scale(rigid, reference) < inflation - 0.03


def test_rigid_is_the_default_and_bad_anchor_is_rejected():
    reference = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    target = np.linalg.norm(
        reference[:, None, :] - reference[None, :, :], axis=2
    )
    default, _ = spatial_smacof(target, reference, coordinate_weights=1.0, max_iter=50)
    rigid, _ = spatial_smacof(
        target, reference, coordinate_weights=1.0, anchor="rigid", max_iter=50
    )
    assert np.allclose(default, rigid)
    with pytest.raises(ValueError, match="anchor must be one of"):
        spatial_smacof(target, reference, anchor="isometric")
