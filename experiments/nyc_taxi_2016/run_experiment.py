"""Single staged command for the sparse full-network experiment."""

from __future__ import annotations

import argparse
from pathlib import Path

from .calibrate_sparse_lambdas import run_calibration
from .config import load_config
from .fit_sparse_network_isolated import fit_all_states
from .manifest import finalize_render_manifest
from .render_sparse_comparisons import main as render_comparisons
from .render_sparse_results import main as render_results
from .run_sparse_network import prepare_observations


def run_stage(stage: str, *, config_path: Path, input_csv: Path | None) -> None:
    """Dispatch one reproducible stage or the selected-model full refresh."""
    config = load_config(config_path)
    if stage in {"prepare", "all"}:
        if input_csv is None:
            raise ValueError("--input is required for prepare and all")
        prepare_observations(input_csv, config)
    if stage == "calibrate":
        run_calibration(config_path)
    if stage in {"fit", "all"}:
        fit_all_states(config_path)
    if stage in {"render", "all"}:
        render_results(config_path)
        render_comparisons(config_path)
        analysis_dir = config.output_dir / "sparse_analysis"
        finalize_render_manifest(config, sorted(analysis_dir.iterdir()))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "stage", choices=("prepare", "calibrate", "fit", "render", "all")
    )
    parser.add_argument("--input", type=Path)
    parser.add_argument(
        "--config", type=Path, default=Path(__file__).with_name("config.toml")
    )
    args = parser.parse_args()
    run_stage(args.stage, config_path=args.config, input_csv=args.input)


if __name__ == "__main__":
    main()
