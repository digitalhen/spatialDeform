import numpy as np

from cartogram.graph import degree, edge_endpoints, shortest_path_matrix


def _net():
    return {
        "nodes": [{"id": "A", "lon": 0, "lat": 0}, {"id": "B", "lon": 0, "lat": 0},
                  {"id": "C", "lon": 0, "lat": 0}],
        "edges": [{"id": "AB", "source": "A", "target": "B"},
                  {"id": "BC", "source": "B", "target": "C"},
                  {"id": "XY", "source": "A", "target": "Z"}],  # dangling
    }


def test_edge_endpoints_drops_dangling():
    pairs, kept = edge_endpoints(_net())
    assert pairs == [(0, 1), (1, 2)]
    assert kept == [0, 1]


def test_shortest_path_is_additive_chain():
    pairs, _ = edge_endpoints(_net())
    d = shortest_path_matrix(3, pairs, np.array([10.0, 5.0]))
    # A->C must equal A->B + B->C over the chain.
    assert d[0, 2] == 15.0
    assert d[0, 1] == 10.0
    assert np.allclose(d, d.T)


def test_degree_counts_both_ends():
    deg = degree(_net())
    assert list(deg) == [1, 2, 1]
