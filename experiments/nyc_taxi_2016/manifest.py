"""Small, auditable provenance manifest for downloaded and derived artifacts."""

from __future__ import annotations

import hashlib
import json
import platform
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from .config import ExperimentConfig


def sha256_file(path: str | Path, *, chunk_size: int = 1 << 20) -> str:
    """Return the SHA-256 digest of a file without loading it all into memory."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def runtime_versions() -> dict[str, str]:
    """Capture versions that materially affect numerical reproducibility."""
    versions = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "numpy": np.__version__,
    }
    for package in ("geopandas", "networkx", "osmnx", "pandas", "sklearn"):
        try:
            module = __import__(package)
            versions[package] = str(module.__version__)
        except (ImportError, AttributeError):
            continue
    return versions


def load_manifest(path: str | Path) -> dict[str, Any]:
    """Load a manifest, returning a valid empty document when it is absent."""
    manifest_path = Path(path)
    if not manifest_path.exists():
        return {"schema_version": 1, "artifacts": {}, "runtime": runtime_versions()}
    with manifest_path.open(encoding="utf-8") as handle:
        return json.load(handle)


def record_artifact(
    manifest_path: str | Path,
    *,
    name: str,
    path: str | Path,
    source_url: str | None = None,
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Record one artifact atomically, including its digest and optional source."""
    artifact_path = Path(path).resolve()
    if not artifact_path.is_file():
        raise FileNotFoundError(f"Cannot record missing artifact: {artifact_path}")

    destination = Path(manifest_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    document = load_manifest(destination)
    artifact: dict[str, Any] = {
        "path": str(artifact_path),
        "bytes": artifact_path.stat().st_size,
        "sha256": sha256_file(artifact_path),
        "recorded_at": datetime.now(UTC).isoformat(),
    }
    if source_url is not None:
        artifact["source_url"] = source_url
    if metadata:
        artifact["metadata"] = metadata
    document.setdefault("artifacts", {})[name] = artifact
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    temporary.write_text(
        json.dumps(document, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    temporary.replace(destination)
    return artifact


def verify_artifact(manifest_path: str | Path, name: str) -> bool:
    """Return whether the named artifact still matches its manifest digest."""
    document = load_manifest(manifest_path)
    artifact = document.get("artifacts", {}).get(name)
    if artifact is None:
        return False
    path = Path(artifact["path"])
    return path.is_file() and sha256_file(path) == artifact["sha256"]


def sparse_method(config: ExperimentConfig) -> dict[str, float | int]:
    """Return the complete deformation method recorded for every fit."""
    return {
        "prior_count": config.sparse.prior_count,
        "ratio_lower_quantile": config.sparse.ratio_lower_quantile,
        "ratio_upper_quantile": config.sparse.ratio_upper_quantile,
        "edge_weight": config.sparse.edge_weight,
        "displacement_smooth_weight": config.sparse.displacement_smooth_weight,
        "geo_weight": config.sparse.geo_weight,
        "max_iter": config.sparse.max_iter,
        "tol": config.sparse.tol,
        "temporal_weight": 0.0,
    }


def stable_digest(value: Any) -> str:
    """Hash a JSON-compatible value with deterministic ordering."""
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def fit_fingerprint(config: ExperimentConfig) -> str:
    """Identify the exact graph, observations and parameters entering a fit."""
    observations = config.artifacts_dir / "sparse_node_observations.parquet"
    required = (config.osm_graph_file, observations)
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Cannot fingerprint missing fit inputs: {missing}")
    return stable_digest(
        {
            "method": sparse_method(config),
            "graph_sha256": sha256_file(config.osm_graph_file),
            "observations_sha256": sha256_file(observations),
        }
    )


def write_prepare_manifest(
    config: ExperimentConfig,
    *,
    input_csv: Path,
    input_rows: int,
    retained_rows: int,
    date_min: str,
    date_max: str,
) -> Path:
    """Record the coordinate-bearing source and prepared sparse constraints."""
    observations = config.artifacts_dir / "sparse_node_observations.parquet"
    document = {
        "schema_version": 1,
        "input": {
            "path": str(input_csv.resolve()),
            "sha256": sha256_file(input_csv),
            "rows": input_rows,
            "date_min": date_min,
            "date_max": date_max,
            "test_csv_excluded": "trip duration is unavailable",
        },
        "retained_rows": retained_rows,
        "boundary_sha256": sha256_file(config.boundary_file),
        "graph_sha256": sha256_file(config.osm_graph_file),
        "observations_sha256": sha256_file(observations),
        "method": {
            "prior_count": config.sparse.prior_count,
            "ratio_lower_quantile": config.sparse.ratio_lower_quantile,
            "ratio_upper_quantile": config.sparse.ratio_upper_quantile,
        },
        "runtime": runtime_versions(),
        "recorded_at": datetime.now(UTC).isoformat(),
    }
    destination = config.artifacts_dir / "sparse_prepare_manifest.json"
    destination.write_text(json.dumps(document, indent=2, sort_keys=True) + "\n")
    return destination


def write_fit_manifest(
    config: ExperimentConfig,
    *,
    node_count: int,
    edge_count: int,
    state_count: int,
    output_paths: list[Path],
) -> dict[str, Any]:
    """Write an immutable content-addressed run manifest and current pointer."""
    fingerprint = fit_fingerprint(config)
    outputs = {
        path.name: {
            "path": str(path.resolve()),
            "sha256": sha256_file(path),
            "bytes": path.stat().st_size,
        }
        for path in output_paths
    }
    run_id = stable_digest({"fit_fingerprint": fingerprint, "outputs": outputs})[:16]
    document = {
        "schema_version": 1,
        "run_id": run_id,
        "fit_fingerprint": fingerprint,
        "method": sparse_method(config),
        "graph": {"nodes": node_count, "edges": edge_count},
        "states": state_count,
        "outputs": outputs,
        "runtime": runtime_versions(),
        "recorded_at": datetime.now(UTC).isoformat(),
    }
    run_dir = config.artifacts_dir / "runs"
    run_dir.mkdir(parents=True, exist_ok=True)
    immutable = run_dir / f"{run_id}.json"
    serialized = json.dumps(document, indent=2, sort_keys=True) + "\n"
    if immutable.exists():
        existing = json.loads(immutable.read_text())
        comparable = {
            key: value for key, value in document.items() if key != "recorded_at"
        }
        previous = {
            key: value for key, value in existing.items() if key != "recorded_at"
        }
        if previous != comparable:
            raise RuntimeError(f"Refusing to alter immutable run manifest {immutable}")
        document = existing
        serialized = immutable.read_text()
    else:
        immutable.write_text(serialized)
    config.run_manifest_file.write_text(serialized)
    return document


def validate_fit_manifest(config: ExperimentConfig) -> dict[str, Any]:
    """Reject rendering when config, inputs or fitted outputs have diverged."""
    if not config.run_manifest_file.is_file():
        raise FileNotFoundError("Run manifest is missing; fit the sparse network first")
    document = json.loads(config.run_manifest_file.read_text())
    if document.get("fit_fingerprint") != fit_fingerprint(config):
        raise RuntimeError(
            "Current config, graph or observations do not match the fitted run"
        )
    for artifact in document.get("outputs", {}).values():
        path = Path(artifact["path"])
        if not path.is_file() or sha256_file(path) != artifact["sha256"]:
            raise RuntimeError(f"Fitted output is stale or modified: {path}")
    return document


def finalize_render_manifest(
    config: ExperimentConfig, render_paths: list[Path]
) -> dict[str, Any]:
    """Extend the current fit record with content-addressed analysis outputs."""
    document = validate_fit_manifest(config)
    render_outputs = {
        path.name: {
            "path": str(path.resolve()),
            "sha256": sha256_file(path),
            "bytes": path.stat().st_size,
        }
        for path in render_paths
        if path.is_file()
    }
    document["render_outputs"] = render_outputs
    document["run_id"] = stable_digest(
        {
            "fit_fingerprint": document["fit_fingerprint"],
            "outputs": document["outputs"],
            "render_outputs": render_outputs,
        }
    )[:16]
    document["rendered_at"] = datetime.now(UTC).isoformat()
    serialized = json.dumps(document, indent=2, sort_keys=True) + "\n"
    run_dir = config.artifacts_dir / "runs"
    immutable = run_dir / f"{document['run_id']}.json"
    if immutable.exists():
        existing = json.loads(immutable.read_text())
        ignored = {"recorded_at", "rendered_at"}
        comparable = {
            key: value for key, value in document.items() if key not in ignored
        }
        previous = {key: value for key, value in existing.items() if key not in ignored}
        if previous != comparable:
            raise RuntimeError(f"Refusing to alter immutable run manifest {immutable}")
        document = existing
        serialized = immutable.read_text()
    else:
        immutable.write_text(serialized)
    config.run_manifest_file.write_text(serialized)
    return document


def validate_run_manifest(config: ExperimentConfig) -> dict[str, Any]:
    """Validate both fitted coordinates and every canonical rendered output."""
    document = validate_fit_manifest(config)
    for artifact in document.get("render_outputs", {}).values():
        path = Path(artifact["path"])
        if not path.is_file() or sha256_file(path) != artifact["sha256"]:
            raise RuntimeError(f"Rendered output is stale or modified: {path}")
    return document
