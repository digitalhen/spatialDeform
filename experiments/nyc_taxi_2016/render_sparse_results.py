"""Render PCA, HDBSCAN, static maps, and GIFs for sparse-network outputs."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap, Normalize

from .config import load_config
from .geography import load_osm_reference
from .manifest import validate_fit_manifest
from .representations import cluster_scores, fit_pca, procrustes_shape_displacements

BG, RED, BLUE = "#05070D", "#FF4D6D", "#5EA6FF"
EDGE_CMAP = LinearSegmentedColormap.from_list(
    "displacement_intensity", ["#193A63", BLUE, RED, "#FFD6DE"]
)
TRIP_TIME_CMAP = LinearSegmentedColormap.from_list(
    "aggregated_trip_time", ["#193A63", BLUE, RED, "#FFD6DE"]
)


def _topology(edges, node_ids):
    lookup = {node: i for i, node in enumerate(node_ids)}
    return np.asarray(
        [
            (lookup[source], lookup[target])
            for source, target in zip(edges.source, edges.target, strict=True)
        ],
        dtype=int,
    )


def _incident_node_median_trip_minutes(observations, node_ids):
    """Aggregate OD-pair medians at every node incident to an observation."""
    source = observations[["source", "raw_value"]].rename(columns={"source": "node"})
    target = observations[["target", "raw_value"]].rename(columns={"target": "node"})
    incident = pd.concat([source, target], ignore_index=True)
    medians = incident.groupby("node", sort=False)["raw_value"].median() / 60.0
    return medians.reindex(node_ids).to_numpy(dtype=float)


def _edge_endpoint_median(node_values, topology):
    """Transfer node-level OD summaries to edges without imputing missing nodes."""
    endpoint_values = np.asarray(node_values, dtype=float)[topology]
    finite = np.isfinite(endpoint_values)
    counts = finite.sum(axis=1)
    totals = np.where(finite, endpoint_values, 0.0).sum(axis=1)
    result = np.full(len(topology), np.nan)
    np.divide(totals, counts, out=result, where=counts > 0)
    return result


def _edges(
    axis,
    coordinates,
    topology,
    *,
    displacement=None,
    intensity_max=None,
):
    segments = coordinates[topology]
    if displacement is None:
        collection = LineCollection(segments, colors=BLUE, alpha=0.72, linewidth=0.34)
    else:
        node_intensity = np.linalg.norm(displacement, axis=1)
        edge_intensity = np.mean(node_intensity[topology], axis=1)
        maximum = (
            max(float(np.quantile(edge_intensity, 0.98)), 1e-12)
            if intensity_max is None
            else intensity_max
        )
        collection = LineCollection(
            segments,
            cmap=EDGE_CMAP,
            norm=Normalize(0, maximum),
            alpha=0.86,
            linewidth=0.38,
        )
        collection.set_array(edge_intensity)
    axis.add_collection(collection)
    axis.autoscale_view()
    return collection


def main(config_path: Path | None = None) -> None:
    config = load_config(config_path or Path(__file__).with_name("config.toml"))
    validate_fit_manifest(config)
    output = config.output_dir / "sparse_analysis"
    output.mkdir(parents=True, exist_ok=True)
    stored = np.load(
        config.artifacts_dir / "sparse_network_cartograms.npz", allow_pickle=True
    )
    node_ids, coordinates = stored["node_ids"], stored["coordinates"]
    nodes, edges = load_osm_reference(config)
    topology = _topology(edges, node_ids)
    geographic = np.column_stack([nodes.geometry.x, nodes.geometry.y])
    displacement = coordinates - geographic
    rms = np.sqrt(np.mean(np.sum(displacement**2, axis=2), axis=1))
    models = {
        "raw_displacement": displacement.reshape(168, -1),
        "rms_normalized_displacement": (displacement / rms[:, None, None]).reshape(
            168, -1
        ),
        "procrustes_shape": procrustes_shape_displacements(
            coordinates, geographic
        ).reshape(168, -1),
    }
    summaries = []
    for name, features in models.items():
        pca = fit_pca(name, features, config.analysis)
        labels = cluster_scores(pca.scores, config.analysis)
        np.savez_compressed(
            output / f"{name}_pca.npz",
            scores=pca.scores,
            components=pca.components,
            variance=pca.explained_variance_ratio,
            labels=labels,
        )
        summaries.append(
            {
                "model": name,
                "retained_components": pca.retained_components,
                "variance": pca.explained_variance_ratio[
                    : pca.retained_components
                ].sum(),
                "clusters": len(set(labels) - {-1}),
            }
        )
        fig, ax = plt.subplots(figsize=(7, 5), facecolor=BG)
        ax.set_facecolor(BG)
        ax.scatter(
            pca.scores[:, 0],
            pca.scores[:, 1],
            c=np.where(labels < 0, 0, labels + 1),
            cmap="coolwarm",
            s=32,
        )
        ax.set_title(f"{name.replace('_', ' ')} — PC1/PC2", color="white")
        ax.tick_params(colors="white")
        fig.savefig(
            output / f"{name}_hdbscan.png", dpi=180, facecolor=BG, bbox_inches="tight"
        )
        plt.close(fig)
        for component in range(3):
            if component >= pca.components.shape[0]:
                break
            values = pca.components[component].reshape(len(nodes), 2)
            mode = (
                geographic
                + values
                * max(np.ptp(geographic[:, 0]), np.ptp(geographic[:, 1]))
                * 0.08
            )
            fig, ax = plt.subplots(figsize=(7, 9), facecolor=BG)
            ax.set_facecolor(BG)
            _edges(ax, mode, topology, displacement=mode - geographic)
            ax.set_axis_off()
            ax.set_aspect("equal")
            ax.set_title(
                (
                    f"{name.replace('_', ' ')} | PC{component + 1} | "
                    f"{pca.explained_variance_ratio[component]:.1%}"
                ),
                color="white",
            )
            fig.savefig(
                output / f"{name}_pc{component + 1}.png",
                dpi=160,
                facecolor=BG,
                bbox_inches="tight",
            )
            plt.close(fig)
    pd.DataFrame(summaries).to_csv(output / "pca_hdbscan_summary.csv", index=False)
    observations = pd.read_parquet(
        config.artifacts_dir / "sparse_node_observations.parquet",
        columns=["source", "target", "raw_value"],
    )
    node_trip_minutes = _incident_node_median_trip_minutes(observations, node_ids)
    edge_trip_minutes = _edge_endpoint_median(node_trip_minutes, topology)
    observed_edges = np.isfinite(edge_trip_minutes)
    trip_min, trip_max = np.quantile(edge_trip_minutes[observed_edges], [0.02, 0.98])
    trip_normalizer = Normalize(float(trip_min), float(trip_max), clip=True)
    trip_cmap = TRIP_TIME_CMAP.copy()
    trip_cmap.set_bad("#30343F")
    fig, ax = plt.subplots(figsize=(7, 9), facecolor=BG)
    ax.set_facecolor(BG)
    collection = LineCollection(
        geographic[topology],
        cmap=trip_cmap,
        norm=trip_normalizer,
        alpha=0.84,
        linewidth=0.38,
    )
    collection.set_array(np.ma.masked_invalid(edge_trip_minutes))
    ax.add_collection(collection)
    ax.autoscale_view()
    ax.set_axis_off()
    ax.set_aspect("equal")
    colorbar = fig.colorbar(collection, ax=ax, fraction=0.03, pad=0.015)
    colorbar.set_label(
        "Median OD trip duration associated with edge endpoints (min)",
        color="white",
    )
    colorbar.ax.tick_params(colors="white")
    coverage = float(observed_edges.mean() * 100.0)
    ax.set_title(
        "Original Manhattan OSM drive network\n"
        f"Aggregated taxi OD median duration · edge coverage {coverage:.1f}%",
        color="white",
    )
    fig.savefig(
        output / "original_network.png", dpi=180, facecolor=BG, bbox_inches="tight"
    )
    plt.close(fig)
    pd.DataFrame(
        [
            {
                "road_edges": len(topology),
                "edges_with_endpoint_observations": int(observed_edges.sum()),
                "edge_coverage_percent": coverage,
                "display_quantile_02_minutes": float(trip_min),
                "display_quantile_98_minutes": float(trip_max),
                "median_edge_endpoint_trip_minutes": float(
                    np.nanmedian(edge_trip_minutes)
                ),
            }
        ]
    ).to_csv(output / "original_network_trip_time_summary.csv", index=False)
    fig, ax = plt.subplots(figsize=(7, 9), facecolor=BG)
    ax.set_facecolor(BG)
    ax.set_axis_off()
    ax.set_aspect("equal")
    all_intensity = np.linalg.norm(displacement, axis=2)
    intensity_max = max(float(np.quantile(all_intensity, 0.98)), 1e-12)
    lower = np.minimum(geographic.min(axis=0), coordinates.min(axis=(0, 1)))
    upper = np.maximum(geographic.max(axis=0), coordinates.max(axis=(0, 1)))
    margin = float(np.max(upper - lower)) * 0.04
    scalar = plt.cm.ScalarMappable(norm=Normalize(0, intensity_max), cmap=EDGE_CMAP)
    colorbar = fig.colorbar(scalar, ax=ax, fraction=0.03, pad=0.015)
    colorbar.set_label("Mean endpoint displacement from baseline (m)", color="white")
    colorbar.ax.tick_params(colors="white")

    def update(frame):
        ax.clear()
        ax.set_facecolor(BG)
        _edges(
            ax,
            coordinates[frame],
            topology,
            displacement=displacement[frame],
            intensity_max=intensity_max,
        )
        ax.set_xlim(lower[0] - margin, upper[0] + margin)
        ax.set_ylim(lower[1] - margin, upper[1] + margin)
        ax.set_axis_off()
        ax.set_aspect("equal")
        day = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"][frame // 24]
        ax.set_title(
            f"{day} {frame % 24:02d}:00",
            color="white",
        )

    animation = FuncAnimation(fig, update, frames=168, interval=120)
    animation.save(output / "full_network_168.gif", writer=PillowWriter(fps=8))
    plt.close(fig)


if __name__ == "__main__":
    main()
