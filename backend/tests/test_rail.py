from cartogram.rail import (
    affected_edge_ids,
    build_rail_network,
    build_segment_delay_document,
)


def fixture_sequence():
    return {
        "stopPointSequences": [
            {
                "branchId": 1,
                "stopPoint": [
                    {
                        "id": "A",
                        "name": "Alpha Underground Station",
                        "lat": 51.50,
                        "lon": -0.12,
                    },
                    {
                        "id": "B",
                        "name": "Beta Underground Station",
                        "lat": 51.51,
                        "lon": -0.11,
                    },
                    {
                        "id": "C",
                        "name": "Gamma Underground Station",
                        "lat": 51.52,
                        "lon": -0.10,
                    },
                ],
            }
        ]
    }


def fixture_timetable():
    return {
        "timetable": {
            "departureStopId": "A",
            "routes": [
                {
                    "stationIntervals": [
                        {
                            "id": 1,
                            "intervals": [
                                {"stopId": "B", "timeToArrival": 2},
                                {"stopId": "C", "timeToArrival": 5},
                            ],
                        },
                        {
                            "id": 2,
                            "intervals": [
                                {"stopId": "B", "timeToArrival": 3},
                                {"stopId": "C", "timeToArrival": 7},
                            ],
                        },
                    ],
                    "schedules": [
                        {
                            "name": "Monday to Friday",
                            "knownJourneys": [
                                {"hour": "05", "intervalId": 1},
                                {"hour": "08", "intervalId": 2},
                            ],
                        }
                    ],
                }
            ],
        }
    }


def test_build_rail_network_and_complete_segment_delays():
    lines = [{"id": "test-line", "name": "Test line", "modeName": "tube"}]
    sequences = {("test-line", "outbound"): fixture_sequence()}
    network, routes = build_rail_network("london", lines, sequences)
    statuses = {
        "test-line": [
            {
                "lineStatuses": [
                    {
                        "statusSeverity": 9,
                        "statusSeverityDescription": "Minor Delays",
                        "reason": "Minor delays between Beta and Gamma due to a signal failure.",
                        "disruption": {"category": "RealTime"},
                    }
                ]
            }
        ]
    }
    delays = build_segment_delay_document(
        "london",
        network,
        routes,
        [fixture_timetable()],
        statuses,
        captured_at="2026-07-11T08:00:00+00:00",
    )

    assert len(network["nodes"]) == 3
    assert [edge["id"] for edge in network["edges"]] == ["A-B", "B-C"]
    assert delays["edge_times"]["05"]["A-B"] == 120.0
    assert delays["edge_times"]["08"]["A-B"] == 180.0
    assert delays["edge_delays"]["08"]["A-B"] == 60.0
    assert delays["coverage"]["segments_with_timetable"] == 2
    assert delays["segment_status"]["A-B"]["severity"] == 10
    assert delays["segment_status"]["B-C"]["severity"] == 9
    assert delays["segment_status"]["B-C"]["estimated_delay_seconds"] == 36.0


def test_affected_edge_ids_limits_status_to_mentioned_span():
    names = {"A": "Alpha Station", "B": "Beta Station", "C": "Gamma Station"}
    routes = [{"line": "x", "stops": ["A", "B", "C"]}]
    affected = affected_edge_ids(routes, names, "No service between Beta and Gamma.")
    assert affected == {"B-C"}


def test_affected_edge_ids_crosses_fragmented_route_sequences():
    names = {"A": "Alpha", "B": "Beta", "C": "Gamma", "D": "Delta"}
    routes = [
        {"line": "x", "stops": ["A", "B"]},
        {"line": "x", "stops": ["B", "C"]},
        {"line": "x", "stops": ["C", "D"]},
        {"line": "x", "stops": ["D", "C"]},
        {"line": "x", "stops": ["C", "B"]},
        {"line": "x", "stops": ["B", "A"]},
    ]
    affected = affected_edge_ids(routes, names, "Minor delays between Alpha and Delta.")
    assert affected == {"A-B", "B-A", "B-C", "C-B", "C-D", "D-C"}


def test_closure_is_availability_not_fake_delay_seconds():
    lines = [{"id": "test-line", "name": "Test line", "modeName": "tube"}]
    network, routes = build_rail_network(
        "london", lines, {("test-line", "outbound"): fixture_sequence()}
    )
    statuses = {
        "test-line": [
            {
                "lineStatuses": [
                    {
                        "statusSeverity": 3,
                        "statusSeverityDescription": "Part Suspended",
                        "reason": "No service between Beta and Gamma.",
                    }
                ]
            }
        ]
    }
    delays = build_segment_delay_document(
        "london",
        network,
        routes,
        [],
        statuses,
        captured_at="2026-07-11T08:00:00+00:00",
    )
    status = delays["segment_status"]["B-C"]
    assert status["available"] is False
    assert status["estimated_delay_seconds"] is None
