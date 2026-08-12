"""Publication comparison grids for sparse full-network PCA and HDBSCAN."""

from math import ceil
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

BG, FG = "#05070D", "#EAF5FF"
CMAP = LinearSegmentedColormap.from_list(
    "blue_red", ["#193A63", "#5EA6FF", "#FF4D6D", "#FFD6DE"]
)
SIGNED_CMAP = LinearSegmentedColormap.from_list(
    "contraction_expansion",
    ["#193A63", "#5EA6FF", "#EAF5FF", "#FF4D6D", "#FFD6DE"],
)
MODELS = [
    ("raw_displacement", "Raw displacement"),
    ("rms_normalized_displacement", "RMS-normalised displacement"),
    ("procrustes_shape", "Procrustes shape"),
]


def _topology(edges, node_ids):
    index = {node: position for position, node in enumerate(node_ids)}
    return np.asarray(
        [(index[a], index[b]) for a, b in zip(edges.source, edges.target, strict=True)],
        dtype=int,
    )


def _edge_displacement_distance(displacement, topology):
    """Mean endpoint distance from the baseline for every rendered road edge."""
    node_distance = np.linalg.norm(displacement, axis=1)
    return np.mean(node_distance[topology], axis=1)


def _edge_length_change_percent(coordinates, reference, topology):
    """Signed edge-length change relative to the undeformed network."""
    baseline_segments = reference[topology]
    current_segments = coordinates[topology]
    baseline_length = np.linalg.norm(
        baseline_segments[:, 1] - baseline_segments[:, 0], axis=1
    )
    current_length = np.linalg.norm(
        current_segments[:, 1] - current_segments[:, 0], axis=1
    )
    change = np.zeros_like(current_length)
    np.divide(
        current_length - baseline_length,
        baseline_length,
        out=change,
        where=baseline_length > np.finfo(float).eps,
    )
    return change * 100.0


def _sample_vector_nodes(reference, *, x_cells=8, y_cells=16):
    """Select one node nearest each occupied grid-cell centre."""
    coordinates = np.asarray(reference, dtype=float)
    x_edges = np.linspace(coordinates[:, 0].min(), coordinates[:, 0].max(), x_cells + 1)
    y_edges = np.linspace(coordinates[:, 1].min(), coordinates[:, 1].max(), y_cells + 1)
    x_index = np.clip(np.digitize(coordinates[:, 0], x_edges) - 1, 0, x_cells - 1)
    y_index = np.clip(np.digitize(coordinates[:, 1], y_edges) - 1, 0, y_cells - 1)
    selected = []
    for x_cell in range(x_cells):
        for y_cell in range(y_cells):
            candidates = np.flatnonzero((x_index == x_cell) & (y_index == y_cell))
            if not len(candidates):
                continue
            centre = np.array(
                [
                    (x_edges[x_cell] + x_edges[x_cell + 1]) / 2,
                    (y_edges[y_cell] + y_edges[y_cell + 1]) / 2,
                ]
            )
            selected.append(
                int(
                    candidates[
                        np.argmin(
                            np.linalg.norm(coordinates[candidates] - centre, axis=1)
                        )
                    ]
                )
            )
    return np.asarray(selected, dtype=int)


def _draw(
    axis,
    coordinates,
    displacement,
    topology,
    title,
    *,
    normalizer=None,
    limits=None,
    edge_values=None,
    cmap=CMAP,
):
    segments = coordinates[topology]
    intensity = (
        _edge_displacement_distance(displacement, topology)
        if edge_values is None
        else edge_values
    )
    if normalizer is None:
        upper = max(float(np.quantile(intensity, 0.98)), 1e-12)
        normalizer = Normalize(0, upper)
    collection = LineCollection(
        segments, cmap=cmap, norm=normalizer, linewidth=0.36, alpha=0.82
    )
    collection.set_array(intensity)
    axis.add_collection(collection)
    if limits is None:
        axis.autoscale_view()
    else:
        axis.set_xlim(*limits[0])
        axis.set_ylim(*limits[1])
    axis.set_aspect("equal")
    axis.set_axis_off()
    axis.set_facecolor(BG)
    axis.set_title(title, color=FG, fontsize=8)


def _format_hour_ranges(hours):
    """Compact a sequence of hour integers into readable contiguous ranges."""
    if not hours:
        return "mixed hours"
    groups = [[hours[0]]]
    for hour in hours[1:]:
        if hour == groups[-1][-1] + 1:
            groups[-1].append(hour)
        else:
            groups.append([hour])
    return ", ".join(
        f"{group[0]:02d}:00"
        if len(group) == 1
        else f"{group[0]:02d}:00–{group[-1]:02d}:00"
        for group in groups
    )


def render_rms_hdbscan_eom_2x2(config, out, node_ids, states, reference, edges):
    """Render the four persistent RMS-normalised EOM regimes on one scale."""
    topology = _topology(edges, node_ids)
    labels = np.load(out / "rms_normalized_displacement_pca.npz")["labels"]
    clusters = sorted(
        (int(value) for value in np.unique(labels) if value >= 0),
        key=lambda cluster: int(np.sum(labels == cluster)),
        reverse=True,
    )
    if len(clusters) != 4:
        raise ValueError(f"Expected four RMS-normalised EOM clusters; found {clusters}")
    prepared = []
    for cluster in clusters:
        mask = labels == cluster
        mean = states[mask].mean(axis=0)
        displacement = mean - reference
        edge_change = _edge_length_change_percent(mean, reference, topology)
        hour_counts = np.bincount(np.flatnonzero(mask) % 24, minlength=24)
        threshold = max(2, int(hour_counts.max()) - 1)
        dominant_hours = np.flatnonzero(hour_counts >= threshold).tolist()
        prepared.append(
            (
                cluster,
                int(mask.sum()),
                mean,
                displacement,
                edge_change,
                _format_hour_ranges(dominant_hours),
            )
        )
    maximum = max(
        float(
            np.quantile(np.abs(np.concatenate([item[4] for item in prepared])), 0.98)
        ),
        1e-12,
    )
    normalizer = Normalize(-maximum, maximum)
    figure, axes = plt.subplots(
        2, 2, figsize=(11, 13), facecolor=BG, constrained_layout=True
    )
    summary = []
    for axis, (
        cluster,
        count,
        mean,
        displacement,
        edge_change,
        dominant_hours,
    ) in zip(axes.flat, prepared, strict=True):
        collection = LineCollection(
            mean[topology],
            cmap=SIGNED_CMAP,
            norm=normalizer,
            linewidth=0.42,
            alpha=0.86,
        )
        collection.set_array(edge_change)
        axis.add_collection(collection)
        axis.autoscale_view()
        axis.set_aspect("equal")
        axis.set_axis_off()
        axis.set_facecolor(BG)
        axis.set_title(
            f"RMS-normalised · EOM C{cluster} · n={count}\n{dominant_hours}",
            color=FG,
            fontsize=11,
        )
        summary.append(
            {
                "cluster": cluster,
                "slots": count,
                "dominant_hours": dominant_hours,
                "mean_displacement_m": float(
                    np.mean(np.linalg.norm(displacement, axis=1))
                ),
                "median_edge_length_change_percent": float(np.median(edge_change)),
            }
        )
    colorbar = figure.colorbar(
        plt.cm.ScalarMappable(norm=normalizer, cmap=SIGNED_CMAP),
        ax=axes,
        orientation="horizontal",
        fraction=0.025,
        pad=0.025,
    )
    colorbar.set_label("Edge length change from baseline (%)", color=FG)
    colorbar.ax.tick_params(colors=FG)
    figure.suptitle(
        "RMS-normalised HDBSCAN EOM regimes (noise excluded)",
        color=FG,
        fontsize=15,
    )
    figure.savefig(
        out / "rms_normalized_hdbscan_eom_2x2.png",
        dpi=190,
        facecolor=BG,
        bbox_inches="tight",
    )
    plt.close(figure)
    pd.DataFrame(summary).to_csv(
        out / "rms_normalized_hdbscan_eom_summary.csv", index=False
    )


def render_raw_hdbscan_eom_grid(config, out, node_ids, states, reference, edges):
    """Render every non-noise raw-displacement EOM cluster."""
    topology = _topology(edges, node_ids)
    labels = np.load(out / "raw_displacement_pca.npz")["labels"]
    clusters = sorted(int(value) for value in np.unique(labels) if value >= 0)
    prepared = []
    for cluster in clusters:
        mask = labels == cluster
        mean = states[mask].mean(axis=0)
        displacement = mean - reference
        intensity = np.mean(np.linalg.norm(displacement[topology], axis=2), axis=1)
        prepared.append((cluster, int(mask.sum()), mean, intensity))
    upper = max(
        float(np.quantile(np.concatenate([item[3] for item in prepared]), 0.98)), 1e-12
    )
    normalizer = Normalize(0, upper)
    columns = 4
    rows = ceil(len(prepared) / columns)
    figure, axes = plt.subplots(
        rows,
        columns,
        figsize=(14, 4.7 * rows),
        facecolor=BG,
        constrained_layout=True,
        squeeze=False,
    )
    interpretation = []
    for position, axis in enumerate(axes.flat):
        if position >= len(prepared):
            axis.set_facecolor(BG)
            axis.set_axis_off()
            continue
        cluster, count, mean, intensity = prepared[position]
        collection = LineCollection(
            mean[topology], cmap=CMAP, norm=normalizer, linewidth=0.40, alpha=0.86
        )
        collection.set_array(intensity)
        axis.add_collection(collection)
        axis.autoscale_view()
        axis.set_aspect("equal")
        axis.set_axis_off()
        axis.set_facecolor(BG)
        axis.set_title(
            f"Raw displacement · EOM C{cluster} · n={count}", color=FG, fontsize=10
        )
        interpretation.append(
            {
                "cluster": cluster,
                "slots": count,
                "mean_displacement_m": float(
                    np.mean(np.linalg.norm(mean - reference, axis=1))
                ),
            }
        )
    colorbar = figure.colorbar(
        plt.cm.ScalarMappable(norm=normalizer, cmap=CMAP),
        ax=axes,
        orientation="horizontal",
        fraction=0.022,
        pad=0.02,
    )
    colorbar.set_label("Mean edge displacement intensity (m)", color=FG)
    colorbar.ax.tick_params(colors=FG)
    figure.suptitle(
        "Raw-displacement HDBSCAN EOM clusters (noise excluded)", color=FG, fontsize=15
    )
    figure.savefig(
        out / "raw_displacement_hdbscan_eom_grid.png",
        dpi=185,
        facecolor=BG,
        bbox_inches="tight",
    )
    plt.close(figure)
    pd.DataFrame(interpretation).to_csv(
        out / "raw_hdbscan_eom_interpretation.csv", index=False
    )


def render_hdbscan_calendars(out, model_data):
    """Render all 168 labels as weekday-by-hour EOM-cluster calendars."""
    figure, axes = plt.subplots(
        3, 1, figsize=(14, 8.5), facecolor=BG, constrained_layout=True
    )
    weekdays = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    for axis, (key, label) in zip(axes, MODELS, strict=True):
        labels = model_data[key][1]["labels"].reshape(7, 24)
        masked = np.ma.masked_where(labels < 0, labels)
        palette = plt.colormaps["turbo"].resampled(max(int(masked.max()) + 1, 2))
        palette.set_bad("#30343F")
        image = axis.imshow(
            masked, aspect="auto", cmap=palette, interpolation="nearest"
        )
        axis.set_facecolor(BG)
        axis.set_title(f"{label} · HDBSCAN EOM clusters", color=FG)
        axis.set_yticks(range(7), weekdays)
        axis.set_xticks(range(24), [f"{hour:02d}" for hour in range(24)])
        axis.tick_params(colors=FG, labelsize=8)
        axis.set_xlabel("Hour", color=FG)
        axis.set_ylabel("Weekday", color=FG)
        figure.colorbar(image, ax=axis, fraction=0.012, pad=0.01, label="Cluster")
    figure.savefig(
        out / "hdbscan_EOM_168_temporal_calendars.png",
        dpi=190,
        facecolor=BG,
        bbox_inches="tight",
    )
    plt.close(figure)


def main(config_path: Path | None = None):
    config = load_config(config_path or Path(__file__).with_name("config.toml"))
    validate_fit_manifest(config)
    out = config.output_dir / "sparse_analysis"
    out.mkdir(parents=True, exist_ok=True)
    stored = np.load(
        config.artifacts_dir / "sparse_network_cartograms.npz", allow_pickle=True
    )
    node_ids, states = stored["node_ids"], stored["coordinates"]
    nodes, edges = load_osm_reference(config)
    reference = np.column_stack([nodes.geometry.x, nodes.geometry.y])
    topology = _topology(edges, node_ids)
    span = max(np.ptp(reference[:, 0]), np.ptp(reference[:, 1]))
    model_data = {}
    for key, label in MODELS:
        z = np.load(out / f"{key}_pca.npz")
        model_data[key] = (label, z)

    # Explained and cumulative variance comparison.
    fig, axes = plt.subplots(
        1, 2, figsize=(11, 4.2), facecolor=BG, constrained_layout=True
    )
    colors = ["#FF4D6D", "#5EA6FF", "#7DD3FC"]
    for (key, label), color in zip(MODELS, colors, strict=True):
        variance = model_data[key][1]["variance"][:20]
        x = np.arange(1, len(variance) + 1)
        axes[0].plot(x, variance * 100, marker="o", ms=2.5, color=color, label=label)
        axes[1].plot(
            x, np.cumsum(variance) * 100, marker="o", ms=2.5, color=color, label=label
        )
    for axis, title, ylabel in zip(
        axes,
        ["Explained variance by component", "Cumulative explained variance"],
        ["Variance (%)", "Cumulative variance (%)"],
        strict=True,
    ):
        axis.set_facecolor(BG)
        axis.set_title(title, color=FG)
        axis.set_xlabel("Principal component", color=FG)
        axis.set_ylabel(ylabel, color=FG)
        axis.tick_params(colors=FG)
        axis.grid(color="#193A63", alpha=0.45)
        axis.legend(frameon=False, labelcolor=FG)
    fig.savefig(
        out / "pca_variance_comparison.png", dpi=190, facecolor=BG, bbox_inches="tight"
    )
    plt.close(fig)

    # 3 models x top 3 components; animate negative through positive mode.
    # Components from the three representations have different native units, so
    # their display vectors are normalised to the same cartographic amplitude.
    # Colour measures signed local edge strain relative to the common geographic
    # baseline, using one symmetric scale across every panel and animation frame.
    mode_displays = {}
    peak_edge_changes = []
    for key, _label in MODELS:
        z = model_data[key][1]
        for component in range(3):
            vector = z["components"][component].reshape(-1, 2)
            vector_norm = max(
                float(np.quantile(np.linalg.norm(vector, axis=1), 0.98)), 1e-12
            )
            display = vector / vector_norm * (span * 0.035)
            mode_displays[(key, component)] = display
            for sign in (-1.0, 1.0):
                peak_edge_changes.append(
                    _edge_length_change_percent(
                        reference + sign * display, reference, topology
                    )
                )
    colour_max = max(
        float(np.quantile(np.abs(np.concatenate(peak_edge_changes)), 0.98)), 1e-12
    )
    pca_normalizer = Normalize(-colour_max, colour_max)
    max_offset = max(
        float(np.max(np.abs(display))) for display in mode_displays.values()
    )
    margin = span * 0.025
    x_limits = (
        float(reference[:, 0].min() - max_offset - margin),
        float(reference[:, 0].max() + max_offset + margin),
    )
    y_limits = (
        float(reference[:, 1].min() - max_offset - margin),
        float(reference[:, 1].max() + max_offset + margin),
    )
    moving_figure, moving_axes = plt.subplots(
        3, 3, figsize=(12, 14), facecolor=BG, constrained_layout=True
    )
    moving_collections = {}
    moving_titles = {}
    for row, (key, label) in enumerate(MODELS):
        z = model_data[key][1]
        for col in range(3):
            axis = moving_axes[row, col]
            axis.set_facecolor(BG)
            axis.set_xlim(*x_limits)
            axis.set_ylim(*y_limits)
            axis.set_aspect("equal")
            axis.set_axis_off()
            baseline = LineCollection(
                reference[topology],
                colors="#29435F",
                linewidth=0.24,
                alpha=0.42,
            )
            axis.add_collection(baseline)
            collection = LineCollection(
                reference[topology],
                cmap=SIGNED_CMAP,
                norm=pca_normalizer,
                linewidth=0.40,
                alpha=0.88,
            )
            collection.set_array(np.zeros(len(topology)))
            axis.add_collection(collection)
            variance = float(z["variance"][col])
            title = axis.set_title(
                f"{label} | PC{col + 1} | {variance:.1%} | mode +0.00",
                color=FG,
                fontsize=8,
            )
            moving_collections[(key, col)] = collection
            moving_titles[(key, col)] = title
    colorbar = moving_figure.colorbar(
        plt.cm.ScalarMappable(norm=pca_normalizer, cmap=SIGNED_CMAP),
        ax=moving_axes,
        orientation="horizontal",
        fraction=0.022,
        pad=0.018,
    )
    colorbar.set_label("Edge length change from baseline (%)", color=FG)
    colorbar.ax.tick_params(colors=FG)
    moving_figure.suptitle(
        "PCA modes · moving geometry over fixed geographic baseline",
        color=FG,
        fontsize=15,
    )

    def update_moving(frame):
        amplitude = np.sin(2 * np.pi * frame / 32)
        for row, (key, label) in enumerate(MODELS):
            z = model_data[key][1]
            for col in range(3):
                display = mode_displays[(key, col)] * amplitude
                coordinates = reference + display
                variance = float(z["variance"][col])
                moving_collections[(key, col)].set_segments(coordinates[topology])
                moving_collections[(key, col)].set_array(
                    _edge_length_change_percent(coordinates, reference, topology)
                )
                moving_titles[(key, col)].set_text(
                    f"{label} | PC{col + 1} | {variance:.1%} | mode {amplitude:+.2f}",
                )
        return [*moving_collections.values(), *moving_titles.values()]

    moving_animation = FuncAnimation(
        moving_figure, update_moving, frames=32, interval=125, blit=False
    )
    moving_animation.save(
        out / "pca_3x3_moving_geometry.gif", writer=PillowWriter(fps=8)
    )
    plt.close(moving_figure)

    # A second synchronized view holds the network fixed and animates a
    # spatially balanced sample of displacement vectors.
    sampled_nodes = _sample_vector_nodes(reference)
    arrow_display_gain = 1.25
    vector_x_limits = (
        x_limits[0] - max_offset * (arrow_display_gain - 1),
        x_limits[1] + max_offset * (arrow_display_gain - 1),
    )
    vector_y_limits = (
        y_limits[0] - max_offset * (arrow_display_gain - 1),
        y_limits[1] + max_offset * (arrow_display_gain - 1),
    )
    vector_figure, vector_axes = plt.subplots(
        3, 3, figsize=(12, 14), facecolor=BG, constrained_layout=True
    )
    quivers = {}
    vector_titles = {}
    for row, (key, label) in enumerate(MODELS):
        z = model_data[key][1]
        for col in range(3):
            axis = vector_axes[row, col]
            axis.set_facecolor(BG)
            axis.set_xlim(*vector_x_limits)
            axis.set_ylim(*vector_y_limits)
            axis.set_aspect("equal")
            axis.set_axis_off()
            baseline = LineCollection(
                reference[topology],
                colors="#29435F",
                linewidth=0.27,
                alpha=0.46,
            )
            axis.add_collection(baseline)
            quiver = axis.quiver(
                reference[sampled_nodes, 0],
                reference[sampled_nodes, 1],
                np.zeros(len(sampled_nodes)),
                np.zeros(len(sampled_nodes)),
                color=FG,
                angles="xy",
                scale_units="xy",
                scale=1,
                pivot="tail",
                width=0.0068,
                headwidth=4.8,
                headlength=6.4,
                headaxislength=5.6,
                edgecolor="#EAF5FF",
                linewidth=0.38,
                alpha=0.22,
            )
            variance = float(z["variance"][col])
            title = axis.set_title(
                f"{label} | PC{col + 1} | {variance:.1%} | mode +0.00",
                color=FG,
                fontsize=8,
            )
            quivers[(key, col)] = quiver
            vector_titles[(key, col)] = title
    vector_figure.suptitle(
        "PCA modes · sampled node-displacement vectors",
        color=FG,
        fontsize=15,
    )
    vector_figure.supxlabel(
        "Arrows start at the original network · blue = negative · red = positive · length ×1.25 for legibility",
        color=FG,
        fontsize=10,
    )

    def update_vectors(frame):
        amplitude = np.sin(2 * np.pi * frame / 32)
        arrow_colour = "#4295FF" if amplitude < 0 else "#FF335C"
        outline_colour = "#BBD7FF" if amplitude < 0 else "#FFD6DE"
        if abs(amplitude) < 1e-12:
            arrow_colour = FG
            outline_colour = FG
        for row, (key, label) in enumerate(MODELS):
            z = model_data[key][1]
            for col in range(3):
                display = mode_displays[(key, col)] * amplitude * arrow_display_gain
                quivers[(key, col)].set_UVC(
                    display[sampled_nodes, 0], display[sampled_nodes, 1]
                )
                quivers[(key, col)].set_color(arrow_colour)
                quivers[(key, col)].set_edgecolor(outline_colour)
                quivers[(key, col)].set_alpha(0.20 + 0.80 * abs(amplitude))
                variance = float(z["variance"][col])
                vector_titles[(key, col)].set_text(
                    f"{label} | PC{col + 1} | {variance:.1%} | mode {amplitude:+.2f}"
                )
        return [*quivers.values(), *vector_titles.values()]

    vector_animation = FuncAnimation(
        vector_figure, update_vectors, frames=32, interval=125, blit=False
    )
    vector_animation.save(
        out / "pca_3x3_displacement_vectors.gif", writer=PillowWriter(fps=8)
    )
    plt.close(vector_figure)

    # Top three non-noise HDBSCAN clusters per model; cells show mean raw map.
    fig, axes = plt.subplots(
        3, 3, figsize=(12, 14), facecolor=BG, constrained_layout=True
    )
    summary = []
    for row, (key, label) in enumerate(MODELS):
        labels = model_data[key][1]["labels"]
        clusters = sorted(
            [int(c) for c in np.unique(labels) if c >= 0],
            key=lambda c: int(np.sum(labels == c)),
            reverse=True,
        )[:3]
        for col, axis in enumerate(axes[row]):
            if col >= len(clusters):
                axis.set_facecolor(BG)
                axis.set_axis_off()
                axis.set_title(f"{label} | no third cluster", color=FG, fontsize=8)
                continue
            cluster = clusters[col]
            mask = labels == cluster
            mean = states[mask].mean(axis=0)
            displacement = mean - reference
            _draw(
                axis,
                mean,
                displacement,
                topology,
                f"{label} | cluster {cluster} | n={int(mask.sum())}",
            )
            summary.append(
                {
                    "model": key,
                    "cluster": cluster,
                    "slots": int(mask.sum()),
                    "mean_displacement_m": float(
                        np.mean(np.linalg.norm(displacement, axis=1))
                    ),
                }
            )
    fig.savefig(
        out / "hdbscan_3x3_cluster_means.png",
        dpi=180,
        facecolor=BG,
        bbox_inches="tight",
    )
    plt.close(fig)
    pd.DataFrame(summary).to_csv(out / "hdbscan_cluster_summary.csv", index=False)
    render_hdbscan_calendars(out, model_data)
    render_raw_hdbscan_eom_grid(config, out, node_ids, states, reference, edges)
    render_rms_hdbscan_eom_2x2(config, out, node_ids, states, reference, edges)


if __name__ == "__main__":
    main()
