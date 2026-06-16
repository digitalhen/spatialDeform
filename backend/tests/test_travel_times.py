import numpy as np

from cartogram.travel_times import congestion, synthetic_hourly, time_arrays


def _net():
    return {
        "city": "test",
        "nodes": [{"id": "A", "lon": 0, "lat": 0}, {"id": "B", "lon": 0, "lat": 0}],
        "edges": [{"id": "AB", "source": "A", "target": "B", "length_m": 1000.0}],
    }


def test_synthetic_hourly_peaks_above_freeflow():
    hourly = synthetic_hourly(_net(), ref_speed=10.0,
                              diurnal={"03": ("03:00", 1.0), "08": ("08:00", 2.0)})
    t03 = hourly["edge_times"]["03"]["AB"]
    t08 = hourly["edge_times"]["08"]["AB"]
    assert t08 > t03  # rush hour is slower
    assert t03 == 100.0  # 1000 m / 10 m/s at free flow


def test_congestion_is_zero_at_freeflow_and_one_at_peak():
    hourly = synthetic_hourly(_net(), ref_speed=10.0,
                              diurnal={"03": ("03:00", 1.0), "08": ("08:00", 2.0)},
                              jitter=0.0)
    edges = _net()["edges"]
    _, times, free = time_arrays(edges, hourly)
    cong = congestion(times, free)
    assert cong["03"][0] == 0.0
    assert cong["08"][0] == 1.0
    assert np.isclose(free[0], 100.0)
