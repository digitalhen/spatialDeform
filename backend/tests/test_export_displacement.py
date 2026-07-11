import importlib.util
import pathlib
import sys


SCRIPTS = pathlib.Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

SPEC = importlib.util.spec_from_file_location(
    "export_frontend_json",
    SCRIPTS / "07_export_frontend_json.py",
)
export_frontend_json = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(export_frontend_json)


def square_carto() -> dict:
    baseline = [(0.0, 0.0), (2.0, 0.0), (2.0, 2.0), (0.0, 2.0)]
    low = [(0.5, 0.5), (1.5, 0.5), (1.5, 1.5), (0.5, 1.5)]
    high = [(-0.5, -0.5), (2.5, -0.5), (2.5, 2.5), (-0.5, 2.5)]
    return {
        "timeframes": [{"id": "05"}, {"id": "14"}, {"id": "08"}],
        "nodes": [
            {
                "id": str(i),
                "layouts": {
                    "05": list(low[i]),
                    "14": list(baseline[i]),
                    "08": list(high[i]),
                },
            }
            for i in range(4)
        ],
        "edges": [
            {
                "source": "0",
                "target": "1",
                "congestion": {"05": 0.1, "14": 0.5, "08": 0.9},
            },
            {
                "source": "2",
                "target": "3",
                "congestion": {"05": 0.2, "14": 0.5, "08": 0.8},
            },
        ],
    }


def test_mds_signed_radial_displacement_marks_contraction_and_expansion():
    displacement = export_frontend_json.mds_signed_radial_displacements_from_baseline(
        square_carto(),
        "14",
    )
    magnitude = export_frontend_json.mds_displacement_magnitudes_from_baseline(
        square_carto(),
        "14",
    )

    assert displacement["05"] < 0
    assert displacement["14"] == 0
    assert displacement["08"] > 0
    assert magnitude["05"] > 0
    assert magnitude["08"] > 0


def test_regional_congestion_scores_keep_low_delay_negative():
    scores = export_frontend_json.regional_congestion_scores(square_carto(), "14")

    assert scores["05"]["0"] < 0
    assert scores["05"]["2"] < 0
    assert scores["08"]["0"] > 0
    assert scores["08"]["2"] > 0


def test_delay_contrast_targets_come_from_raw_delay_not_hour_labels():
    states = {
        "05": {"raw_average_delay": 0.01},
        "08": {"raw_average_delay": 0.07},
        "14": {"raw_average_delay": 0.05},
        "18": {"raw_average_delay": 0.04},
    }

    targets, contrast = export_frontend_json.delay_contrast_targets(
        states,
        ["05", "08", "14", "18"],
        "14",
        min_nonzero=0.12,
    )

    assert contrast["05"] < 0
    assert contrast["08"] > 0
    assert contrast["18"] < 0
    assert targets["14"] == 0
    assert targets["05"] > targets["08"] > 0
    assert targets["18"] > 0


def test_delay_intensities_track_measured_delay():
    intensities = export_frontend_json.delay_intensities(
        {
            "05": {"raw_average_delay": 0.01},
            "14": {"raw_average_delay": 0.05},
            "08": {"raw_average_delay": 0.07},
        },
        ["05", "14", "08"],
    )

    assert intensities["05"] == 0
    assert 0 < intensities["14"] < 1
    assert intensities["08"] == 1


def test_stabilized_layout_contracts_low_and_expands_high_without_outliers():
    carto = square_carto()
    export_frontend_json.stabilize_layouts_from_baseline(
        carto,
        "14",
        target_intensity={"05": 1.0, "14": 0.0, "08": 0.5},
        delay_contrast={"05": -0.04, "14": 0.0, "08": 0.02},
        min_scale_delta=0.04,
        max_scale_delta=0.12,
        residual_gain=0.45,
        max_residual=0.012,
    )

    displacement = export_frontend_json.mds_signed_radial_displacements_from_baseline(
        carto,
        "14",
    )
    magnitude = export_frontend_json.mds_displacement_magnitudes_from_baseline(carto, "14")

    assert displacement["05"] < 0
    assert displacement["08"] > 0
    assert magnitude["05"] < 0.2
    assert magnitude["08"] < 0.2


def test_drop_warped_render_outlier_edges_only_removes_long_display_edges():
    carto = square_carto()
    carto["edges"].append({
        "source": "0",
        "target": "2",
        "congestion": {"05": 0.0, "14": 0.0, "08": 0.0},
    })

    dropped = export_frontend_json.drop_warped_render_outlier_edges(carto, max_dist=3.5)

    assert dropped == 1
    assert len(carto["edges"]) == 2
