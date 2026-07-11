from cartogram.geo import polyline_length_m
from cartogram.osm_project import _fallback_edge_coords


def test_fallback_uses_original_stop_chord_when_osm_nodes_match():
    graph = object()
    source = {
        "id": "a",
        "lon": 0.0,
        "lat": 0.0,
        "original_lon": -0.1,
        "original_lat": 51.5,
    }
    target = {
        "id": "b",
        "lon": 0.0,
        "lat": 0.0,
        "original_lon": -0.1008,
        "original_lat": 51.5005,
    }

    coords = _fallback_edge_coords(graph, "osm-1", "osm-1", source, target)

    assert coords == [[-0.1, 51.5], [-0.1008, 51.5005]]
    assert polyline_length_m(coords) > 1.0
