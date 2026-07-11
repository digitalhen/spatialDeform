from cartogram.delay_states import (
    TEMPORAL_BUCKETS,
    bucket_for_hour,
    build_temporal_buckets,
    state_for_hour,
)


def test_delay_buckets_match_observed_trend_groups():
    assert bucket_for_hour("05") == "low"
    assert bucket_for_hour("08") == "peak"
    assert bucket_for_hour("11") == "daytime"
    assert bucket_for_hour("18") == "daytime"
    assert bucket_for_hour("21") == "daytime"
    assert bucket_for_hour("23") == "easing"


def test_visual_intensity_exaggerates_peak_without_changing_raw_delay():
    state = state_for_hour("08", 0.062595)

    assert state["raw_average_delay"] == 0.062595
    assert state["delay_bucket"] == "peak"
    assert state["visual_intensity"] == 0.8


def test_state_includes_temporal_bucket_metadata():
    state = state_for_hour("14", 0.061703)

    assert state["bucket_id"] == "daytime"
    assert state["display_label"] == "14:00 BASELINE"
    assert state["timestamp_range"] == "14:00"
    assert state["animation_order"] == 0


def test_daytime_representative_hour_is_14():
    daytime = next(b for b in TEMPORAL_BUCKETS if b["bucket_id"] == "daytime")
    assert daytime["representative_hour"] == "14"


def test_build_temporal_buckets_uses_representative_delays():
    delay_by_hour = {
        "05": 0.013844,
        "08": 0.062595,
        "14": 0.061703,
        "23": 0.056427,
    }
    buckets = build_temporal_buckets(delay_by_hour)

    assert len(buckets) == 4
    assert buckets[0]["bucket_id"] == "daytime"
    assert buckets[0]["representative_timeframe_id"] == "14"
    assert buckets[0]["raw_average_delay"] == 0.061703
    assert buckets[0]["animation_order"] == 0
    assert buckets[1]["bucket_id"] == "low"
    assert buckets[1]["visual_intensity"] == 1.0
    assert buckets[2]["representative_timeframe_id"] == "08"
