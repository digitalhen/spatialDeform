from cartogram.rail_overlay import attach_rail_overlay


def test_attach_rail_overlay_adds_renderable_nodes_edges_and_delay_metadata():
    cartogram = {
        "version": "0.1",
        "timeframes": [{"id": "05"}, {"id": "14"}],
        "nodes": [
            {
                "id": "a",
                "name": "A",
                "lat": 51.50,
                "lon": -0.12,
                "layouts": {"05": [0.1, 0.1], "14": [0.2, 0.2]},
            },
            {
                "id": "b",
                "name": "B",
                "lat": 51.50,
                "lon": -0.10,
                "layouts": {"05": [0.8, 0.1], "14": [0.7, 0.2]},
            },
            {
                "id": "c",
                "name": "C",
                "lat": 51.52,
                "lon": -0.10,
                "layouts": {"05": [0.8, 0.8], "14": [0.7, 0.7]},
            },
        ],
        "edges": [{"id": "bus", "source": "a", "target": "b"}],
    }
    rail = {
        "nodes": [
            {
                "id": "r1",
                "name": "Rail One",
                "lat": 51.505,
                "lon": -0.115,
                "lines": ["central"],
                "modes": ["tube"],
            },
            {
                "id": "r2",
                "name": "Rail Two",
                "lat": 51.515,
                "lon": -0.105,
                "lines": ["central"],
                "modes": ["tube"],
            },
        ],
        "edges": [
            {
                "id": "r1-r2",
                "source": "r1",
                "target": "r2",
                "routes": ["central"],
                "modes": ["tube"],
                "mode": "tube",
                "geometry": [[-0.115, 51.505], [-0.105, 51.515]],
            }
        ],
    }
    delays = {
        "generated_at": "2026-07-11T08:00:00Z",
        "line_status": {"central": {"severity": 9}},
        "edge_times": {"05": {"r1-r2": 60}, "14": {"r1-r2": 70}},
        "edge_delays": {"05": {"r1-r2": 0}, "14": {"r1-r2": 10}},
        "congestion": {"05": {"r1-r2": 0}, "14": {"r1-r2": 1}},
        "segment_status": {"r1-r2": {"severity": 9, "description": "Minor Delays"}},
    }

    result = attach_rail_overlay(cartogram, rail, delays)

    assert result["version"] == "0.2"
    assert len(result["nodes"]) == 5
    assert len(result["edges"]) == 2
    station = result["nodes"][-1]
    assert station["type"] == "rail_station"
    assert set(station["layouts"]) == {"05", "14"}
    segment = result["edges"][-1]
    assert segment["mode"] == "tube"
    assert segment["scheduled_delay_seconds"]["14"] == 10.0
    assert segment["current_status"]["severity"] == 9
    assert result["network_summary"]["rail_lines"] == 1
