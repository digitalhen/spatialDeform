"""Configuration for the sparse full-network NYC taxi experiment."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

try:  # pragma: no cover - Python 3.10 support
    import tomllib
except ModuleNotFoundError:  # pragma: no cover
    import tomli as tomllib


@dataclass(frozen=True)
class FilterConfig:
    """Trip-quality filters applied before coordinate snapping."""

    min_duration_s: float = 60.0
    max_duration_s: float = 10_800.0


@dataclass(frozen=True)
class SparseConfig:
    """Robust observation and sparse deformation settings."""

    prior_count: float = 3.0
    ratio_lower_quantile: float = 0.01
    ratio_upper_quantile: float = 0.99
    edge_weight: float = 2.0
    displacement_smooth_weight: float = 6.0
    geo_weight: float = 0.01
    max_iter: int = 300
    tol: float = 1e-6


@dataclass(frozen=True)
class AnalysisConfig:
    """PCA and clustering choices fixed before inspecting temporal labels."""

    variance_target: float = 0.90
    max_pca_components: int = 20
    hdbscan_min_cluster_size: int = 6
    hdbscan_min_samples: int = 3
    hdbscan_cluster_selection_method: str = "eom"
    seed: int = 2016


@dataclass(frozen=True)
class CalibrationConfig:
    """Pre-registered parameter grid and acceptance thresholds."""

    hours: tuple[int, ...] = (0, 8, 13, 18, 22)
    edge_weights: tuple[float, ...] = (1.0, 2.0)
    smooth_weights: tuple[float, ...] = (6.0, 8.0, 10.0)
    geo_weights: tuple[float, ...] = (0.01, 0.03, 0.05)
    controls: tuple[tuple[float, float, float], ...] = (
        (2.0, 6.0, 0.08),
        (2.0, 8.0, 0.08),
    )
    displacement_min_m: float = 350.0
    displacement_max_m: float = 450.0
    local_mean_max_m: float = 35.0
    local_p90_max_m: float = 45.0
    edge_rmse_max_m: float = 35.0
    observation_nrmse_max: float = 0.13


@dataclass(frozen=True)
class ExperimentConfig:
    """Resolved paths and settings for one experiment run."""

    root: Path
    data_dir: Path
    output_dir: Path
    artifacts_dir: Path
    boundary_file: Path
    osm_graph_file: Path
    osm_place_query: str = "Manhattan, New York City, New York, USA"
    osm_network_type: str = "drive"
    highway_filter: str = ""
    filter: FilterConfig = field(default_factory=FilterConfig)
    sparse: SparseConfig = field(default_factory=SparseConfig)
    analysis: AnalysisConfig = field(default_factory=AnalysisConfig)
    calibration: CalibrationConfig = field(default_factory=CalibrationConfig)

    @property
    def manifest_file(self) -> Path:
        return self.artifacts_dir / "manifest.json"

    @property
    def run_manifest_file(self) -> Path:
        return self.artifacts_dir / "sparse_run_manifest.json"


def _tuples(values: dict[str, Any]) -> dict[str, Any]:
    """Convert TOML arrays to immutable tuple-valued calibration fields."""
    result = dict(values)
    for name in ("hours", "edge_weights", "smooth_weights", "geo_weights"):
        if name in result:
            result[name] = tuple(result[name])
    if "controls" in result:
        result["controls"] = tuple(tuple(row) for row in result["controls"])
    return result


def load_config(path: str | Path) -> ExperimentConfig:
    """Load TOML and resolve every path against the experiment directory."""
    config_path = Path(path).resolve()
    with config_path.open("rb") as handle:
        values: dict[str, Any] = tomllib.load(handle)
    root = config_path.parent
    paths = values.get("paths", {})

    def resolve(key: str, default: str) -> Path:
        value = Path(paths.get(key, default))
        return value if value.is_absolute() else (root / value).resolve()

    osm = values.get("osm", {})
    return ExperimentConfig(
        root=root,
        data_dir=resolve("data_dir", "data"),
        output_dir=resolve("output_dir", "output"),
        artifacts_dir=resolve("artifacts_dir", "output/artifacts"),
        boundary_file=resolve("boundary_file", "data/osm/manhattan_boundary.geojson"),
        osm_graph_file=resolve(
            "osm_graph_file", "data/osm/manhattan_full_drive.graphml"
        ),
        osm_place_query=osm.get(
            "place_query", "Manhattan, New York City, New York, USA"
        ),
        osm_network_type=osm.get("network_type", "drive"),
        highway_filter=osm.get("highway_filter", ""),
        filter=FilterConfig(**values.get("filters", {})),
        sparse=SparseConfig(**values.get("sparse", {})),
        analysis=AnalysisConfig(**values.get("analysis", {})),
        calibration=CalibrationConfig(**_tuples(values.get("calibration", {}))),
    )


def ensure_directories(config: ExperimentConfig) -> None:
    """Create experiment-owned runtime directories."""
    for directory in (
        config.data_dir,
        config.output_dir,
        config.artifacts_dir,
        config.osm_graph_file.parent,
        config.boundary_file.parent,
    ):
        directory.mkdir(parents=True, exist_ok=True)
