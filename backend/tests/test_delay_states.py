from cartogram.delay_states import bucket_for_hour, state_for_hour


def test_delay_buckets_match_observed_trend_groups():
    assert bucket_for_hour("05") == "low"
    assert bucket_for_hour("08") == "peak"
    assert bucket_for_hour("11") == "daytime"
    assert bucket_for_hour("21") == "daytime"
    assert bucket_for_hour("23") == "easing"


def test_visual_intensity_exaggerates_peak_without_changing_raw_delay():
    state = state_for_hour("08", 0.062595)

    assert state["raw_average_delay"] == 0.062595
    assert state["delay_bucket"] == "peak"
    assert state["visual_intensity"] == 1.0
