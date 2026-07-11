import numpy as np

from cartogram.geo import pairwise_dist
from cartogram.mds import fit_scale, geo_coefficients, smacof


def test_fit_scale_recovers_known_scale():
    rng = np.random.default_rng(0)
    geo = rng.random((20, 2))
    d_geo = pairwise_dist(geo)
    d_target = d_geo / 3.0  # so the recovered scale should be ~3
    w = np.ones((20, 20))
    np.fill_diagonal(w, 0.0)
    assert np.isclose(fit_scale(d_target, d_geo, w), 3.0, atol=1e-6)


def test_smacof_recovers_target_distances():
    # Points on a line; MDS should reproduce the pairwise distances up to the
    # geographic anchor (here equal to the truth, so it stays put).
    truth = np.array([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0], [3.0, 0.0]])
    delta = pairwise_dist(truth)
    n = 4
    w = np.ones((n, n))
    np.fill_diagonal(w, 0.0)
    total_w = w.sum() / 2
    geo_coef = geo_coefficients(np.ones(n), np.zeros(n, bool), 0.05, 1.0, n, total_w)
    x = smacof(delta, w, truth, None, geo_coef, 0.0, truth + 0.1, iters=200)
    assert np.allclose(pairwise_dist(x), delta, atol=1e-2)


def test_smacof_contracts_and_expands_with_time_distance_scale():
    geo = np.array([
        [-1.0, -1.0],
        [1.0, -1.0],
        [1.0, 1.0],
        [-1.0, 1.0],
    ])
    delta = pairwise_dist(geo)
    n = len(geo)
    w = np.ones((n, n))
    np.fill_diagonal(w, 0.0)
    geo_coef = np.full(n, 0.02)

    low = smacof(0.75 * delta, w, geo, None, geo_coef, 0.0, geo, iters=250)
    baseline = smacof(delta, w, geo, None, geo_coef, 0.0, geo, iters=250)
    high = smacof(1.25 * delta, w, geo, None, geo_coef, 0.0, geo, iters=250)

    def mean_radius(x: np.ndarray) -> float:
        center = x.mean(axis=0)
        return float(np.linalg.norm(x - center, axis=1).mean())

    assert mean_radius(low) < mean_radius(baseline)
    assert mean_radius(high) > mean_radius(baseline)


def test_anchor_boost_increases_geo_weight():
    n = 5
    w = np.ones((n, n))
    np.fill_diagonal(w, 0.0)
    coef = geo_coefficients(np.ones(n), np.array([True, False, False, False, False]),
                            0.1, 25.0, n, w.sum() / 2)
    assert coef[0] > coef[1] * 10
