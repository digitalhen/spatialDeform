from cartogram.station_delay import station_delay_rows, top_station_ids


def test_station_delay_averages_incident_edge_delay():
    net = {
        "nodes": [
            {"id": "A", "name": "Alpha"},
            {"id": "B", "name": "Beta"},
            {"id": "C", "name": "Gamma"},
        ],
        "edges": [
            {"id": "AB", "source": "A", "target": "B"},
            {"id": "BC", "source": "B", "target": "C"},
        ],
    }
    hourly = {
        "version": "0.1",
        "city": "test",
        "unit": "seconds",
        "timeframes": [{"id": "05", "label": "05:00"}, {"id": "08", "label": "08:00"}],
        "edge_times": {
            "05": {"AB": 100.0, "BC": 200.0},
            "08": {"AB": 160.0, "BC": 260.0},
        },
    }

    rows = station_delay_rows(net, hourly)
    beta_08 = next(row for row in rows if row.station_id == "B" and row.hour == "08")

    assert beta_08.delay_seconds == 60.0
    assert beta_08.delay_minutes == 1.0
    assert beta_08.incident_edges == 2
    assert top_station_ids(rows, 1) == ["A"]
