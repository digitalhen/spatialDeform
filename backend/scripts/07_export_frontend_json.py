#!/usr/bin/env python3
"""Package the network, congestion, and MDS layouts into one frontend file.

Writes `data/processed/<city>-bus-cartogram.json` and copies it to
`frontend/public/data/<city>-bus-cartogram.json`, which the frontend loads
directly.
"""

from __future__ import annotations

import _bootstrap  # noqa: F401
import argparse

import numpy as np

from cartogram import config
from cartogram.export import build_cartogram
from cartogram.graph import edge_endpoints
from cartogram.io import read_json, write_json
from cartogram.rail_overlay import attach_rail_overlay
from cartogram.travel_times import congestion as compute_congestion
from cartogram.travel_times import time_arrays

VISUAL_BASELINE_TF = "14"
VISUAL_BUCKET_REPS = ["14", "05", "08", "23"]
VISUAL_MIN_NONZERO_INTENSITY = 0.12
VISUAL_MIN_SCALE_DELTA = 0.07
VISUAL_MAX_SCALE_DELTA = 0.22
VISUAL_MDS_RESIDUAL_GAIN = 0.70
VISUAL_MAX_RESIDUAL = 0.020
VISUAL_META = {
    "14": {
        "bucket_id": "daytime",
        "delay_bucket": "daytime",
        "display_label": "14:00 BASELINE",
        "timestamp_range": "14:00",
        "animation_order": 0,
    },
    "05": {
        "bucket_id": "low",
        "delay_bucket": "low",
        "display_label": "EARLY LOW-DELAY CONTRAST",
        "timestamp_range": "05:00",
        "animation_order": 1,
    },
    "08": {
        "bucket_id": "peak",
        "delay_bucket": "peak",
        "display_label": "MORNING PEAK DELAY",
        "timestamp_range": "08:00",
        "animation_order": 2,
    },
    "11": {
        "bucket_id": "daytime",
        "delay_bucket": "daytime",
        "display_label": "LATE-MORNING VARIATION",
        "timestamp_range": "11:00",
        "animation_order": 3,
    },
    "17": {
        "bucket_id": "daytime",
        "delay_bucket": "daytime",
        "display_label": "EVENING BUILDUP",
        "timestamp_range": "17:00",
        "animation_order": 4,
    },
    "18": {
        "bucket_id": "daytime",
        "delay_bucket": "daytime",
        "display_label": "EVENING VARIATION",
        "timestamp_range": "18:00",
        "animation_order": 5,
    },
    "21": {
        "bucket_id": "daytime",
        "delay_bucket": "daytime",
        "display_label": "LATE DAYTIME EASING",
        "timestamp_range": "21:00",
        "animation_order": 6,
    },
    "23": {
        "bucket_id": "easing",
        "delay_bucket": "easing",
        "display_label": "LATE-EVENING CONTRAST",
        "timestamp_range": "23:00",
        "animation_order": 7,
    },
}


def delay_contrast_targets(
    state_by_id: dict[str, dict],
    tf_ids: list[str],
    baseline_tf: str,
    min_nonzero: float,
) -> tuple[dict[str, float], dict[str, float]]:
    """Return visual target strengths derived from measured delay contrast.

    Strength is positive and normalized 0..1; contraction/expansion direction is
    carried by the underlying MDS delta and signed regional congestion contrast.
    """
    baseline_delay = float(
        state_by_id.get(baseline_tf, {}).get("raw_average_delay", 0.0)
    )
    contrast = {
        tf: float(state_by_id.get(tf, {}).get("raw_average_delay", baseline_delay))
        - baseline_delay
        for tf in tf_ids
    }
    max_abs = max((abs(v) for v in contrast.values()), default=0.0)
    if max_abs <= 1e-12:
        return {tf: 0.0 for tf in tf_ids}, contrast
    targets = {}
    for tf, delta in contrast.items():
        if tf == baseline_tf or abs(delta) <= 1e-12:
            targets[tf] = 0.0
            continue
        strength = float(np.sqrt(abs(delta) / max_abs))
        targets[tf] = max(min_nonzero, min(1.0, strength))
    return targets, contrast


def delay_intensities(
    state_by_id: dict[str, dict], tf_ids: list[str]
) -> dict[str, float]:
    """Normalize measured delay into a 0..1 visual congestion intensity."""
    values = {
        tf: float(state_by_id.get(tf, {}).get("raw_average_delay", 0.0))
        for tf in tf_ids
    }
    if not values:
        return {}
    low = min(values.values())
    span = max(values.values()) - low
    if span <= 1e-12:
        return {tf: 0.0 for tf in tf_ids}
    return {tf: (value - low) / span for tf, value in values.items()}


def mds_displacement_magnitudes_from_baseline(
    carto: dict, baseline_tf: str
) -> dict[str, float]:
    """Mean normalized Euclidean layout movement from the visual baseline."""
    tf_ids = [str(tf["id"]).zfill(2) for tf in carto["timeframes"]]
    totals = {tf: 0.0 for tf in tf_ids}
    counts = {tf: 0 for tf in tf_ids}
    for node in carto["nodes"]:
        baseline = node["layouts"].get(baseline_tf)
        if not baseline:
            continue
        bx, by = float(baseline[0]), float(baseline[1])
        for tf in tf_ids:
            point = node["layouts"].get(tf)
            if not point:
                continue
            totals[tf] += float(np.hypot(float(point[0]) - bx, float(point[1]) - by))
            counts[tf] += 1
    return {tf: (totals[tf] / counts[tf] if counts[tf] else 0.0) for tf in tf_ids}


def mds_signed_radial_displacements_from_baseline(
    carto: dict, baseline_tf: str
) -> dict[str, float]:
    """Mean layout movement projected onto each node's baseline radial vector.

    Negative values mean the layout contracts toward the baseline centre;
    positive values mean it expands away from that centre.
    """
    tf_ids = [str(tf["id"]).zfill(2) for tf in carto["timeframes"]]
    baseline_nodes: list[tuple[dict, float, float]] = []
    for node in carto["nodes"]:
        baseline = node["layouts"].get(baseline_tf)
        if baseline:
            baseline_nodes.append((node, float(baseline[0]), float(baseline[1])))
    if not baseline_nodes:
        return {tf: 0.0 for tf in tf_ids}

    center = np.array(
        [
            sum(bx for _, bx, _ in baseline_nodes) / len(baseline_nodes),
            sum(by for _, _, by in baseline_nodes) / len(baseline_nodes),
        ]
    )
    totals = {tf: 0.0 for tf in tf_ids}
    counts = {tf: 0 for tf in tf_ids}

    for node, bx, by in baseline_nodes:
        radial = np.array([bx - center[0], by - center[1]], dtype=float)
        radial_norm = float(np.linalg.norm(radial))
        if radial_norm <= 1e-9:
            continue
        radial = radial / radial_norm
        for tf in tf_ids:
            point = node["layouts"].get(tf)
            if not point:
                continue
            delta = np.array([float(point[0]) - bx, float(point[1]) - by], dtype=float)
            totals[tf] += float(delta @ radial)
            counts[tf] += 1
    return {tf: (totals[tf] / counts[tf] if counts[tf] else 0.0) for tf in tf_ids}


def regional_congestion_scores(
    carto: dict, baseline_tf: str
) -> dict[str, dict[str, float]]:
    """Per-node local delay contrast from incident edge congestion."""
    tf_ids = [str(tf["id"]).zfill(2) for tf in carto["timeframes"]]
    node_ids = [str(n["id"]) for n in carto["nodes"]]
    totals = {tf: {node_id: 0.0 for node_id in node_ids} for tf in tf_ids}
    counts = {tf: {node_id: 0 for node_id in node_ids} for tf in tf_ids}

    for edge in carto["edges"]:
        source = str(edge["source"])
        target = str(edge["target"])
        baseline = float(edge.get("congestion", {}).get(baseline_tf, 0.0))
        for tf in tf_ids:
            current = float(edge.get("congestion", {}).get(tf, baseline))
            # Positive means more delayed than the baseline; negative means
            # faster than the baseline, so low-delay periods warp inward.
            delta = current - baseline
            for node_id in (source, target):
                if node_id in totals[tf]:
                    totals[tf][node_id] += delta
                    counts[tf][node_id] += 1

    scores: dict[str, dict[str, float]] = {}
    for tf in tf_ids:
        values = np.array(
            [
                totals[tf][node_id] / counts[tf][node_id]
                if counts[tf][node_id]
                else 0.0
                for node_id in node_ids
            ]
        )
        scale = float(np.percentile(np.abs(values), 95)) or 1.0
        scores[tf] = {
            node_id: max(-1.0, min(1.0, float(value / scale)))
            for node_id, value in zip(node_ids, values)
        }
    return scores


def stabilize_layouts_from_baseline(
    carto: dict,
    baseline_tf: str,
    target_intensity: dict[str, float],
    delay_contrast: dict[str, float],
    min_scale_delta: float,
    max_scale_delta: float,
    residual_gain: float,
    max_residual: float,
) -> None:
    """Turn raw MDS layouts into a bounded, topology-preserving cartogram.

    Each state is decomposed into an isotropic scale around the baseline centre
    plus its local MDS residual. Delay contrast controls the sign and strength
    of the scale, while the residual is retained at a capped gain so local
    travel-time differences remain visible without producing radial spokes.
    """
    tf_ids = [str(tf["id"]).zfill(2) for tf in carto["timeframes"]]
    eligible = [
        (index, node)
        for index, node in enumerate(carto["nodes"])
        if node["layouts"].get(baseline_tf)
    ]
    if not eligible:
        return

    baseline_points = np.array(
        [node["layouts"][baseline_tf] for _, node in eligible],
        dtype=float,
    )
    center = baseline_points.mean(axis=0)
    for tf in tf_ids:
        if tf == baseline_tf:
            continue
        state_entries = [
            (row, index, node)
            for row, (index, node) in enumerate(eligible)
            if node["layouts"].get(tf)
        ]
        if not state_entries:
            continue

        rows = np.array([row for row, _, _ in state_entries], dtype=int)
        state_points = np.array(
            [node["layouts"][tf] for _, _, node in state_entries],
            dtype=float,
        )
        base = baseline_points[rows]
        base_centered = base - center
        state_centered = state_points - state_points.mean(axis=0)
        baseline_energy = float((base_centered**2).sum()) or 1.0
        raw_scale = float((base_centered * state_centered).sum()) / baseline_energy
        residual = state_centered - raw_scale * base_centered
        residual *= residual_gain

        residual_norm = np.linalg.norm(residual, axis=1)
        over = residual_norm > max_residual
        if np.any(over):
            residual[over] *= (max_residual / residual_norm[over])[:, None]

        contrast = float(delay_contrast.get(tf, 0.0))
        strength = max(0.0, min(1.0, float(target_intensity.get(tf, 0.0))))
        if abs(contrast) <= 1e-12 or strength <= 0.0:
            scale_delta = 0.0
        else:
            amplitude = min_scale_delta + (max_scale_delta - min_scale_delta) * strength
            scale_delta = float(np.copysign(amplitude, contrast))

        final = center + (1.0 + scale_delta) * base_centered + residual
        for point, (_, _, node) in zip(final, state_entries):
            node["layouts"][tf] = [round(float(point[0]), 5), round(float(point[1]), 5)]


def attach_delay_states(carto: dict, city: str) -> dict:
    states_path = config.PROCESSED / f"{city}-delay-states.json"
    if not states_path.exists():
        return carto
    states = read_json(states_path)
    state_by_id = {str(tf["id"]).zfill(2): tf for tf in states.get("timeframes", [])}
    tf_ids = [str(tf["id"]).zfill(2) for tf in carto["timeframes"]]
    target_intensity, delay_contrast = delay_contrast_targets(
        state_by_id,
        tf_ids,
        VISUAL_BASELINE_TF,
        VISUAL_MIN_NONZERO_INTENSITY,
    )
    visual_delay_intensity = delay_intensities(state_by_id, tf_ids)
    stabilize_layouts_from_baseline(
        carto,
        VISUAL_BASELINE_TF,
        target_intensity,
        delay_contrast,
        VISUAL_MIN_SCALE_DELTA,
        VISUAL_MAX_SCALE_DELTA,
        VISUAL_MDS_RESIDUAL_GAIN,
        VISUAL_MAX_RESIDUAL,
    )
    displacement = mds_signed_radial_displacements_from_baseline(
        carto, VISUAL_BASELINE_TF
    )
    displacement_magnitude = mds_displacement_magnitudes_from_baseline(
        carto, VISUAL_BASELINE_TF
    )
    enriched = []
    for tf in carto["timeframes"]:
        tf_id = str(tf["id"]).zfill(2)
        state = state_by_id.get(str(tf["id"]).zfill(2), {})
        visual_meta = VISUAL_META.get(tf_id, {})
        enriched.append(
            {
                **tf,
                "timestamp": state.get("timestamp", tf.get("label", tf["id"])),
                "raw_average_delay": state.get("raw_average_delay", 0.0),
                "delay_bucket": visual_meta.get(
                    "delay_bucket", state.get("delay_bucket", "daytime")
                ),
                "visual_intensity": round(visual_delay_intensity.get(tf_id, 0.0), 4),
                "bucket_id": visual_meta.get(
                    "bucket_id",
                    state.get("bucket_id", state.get("delay_bucket", "daytime")),
                ),
                "display_label": visual_meta.get(
                    "display_label", state.get("display_label")
                ),
                "timestamp_range": visual_meta.get(
                    "timestamp_range", state.get("timestamp_range")
                ),
                "animation_order": visual_meta.get(
                    "animation_order", state.get("animation_order")
                ),
                "mds_baseline_timeframe_id": VISUAL_BASELINE_TF,
                "delay_contrast_from_baseline": round(
                    delay_contrast.get(tf_id, 0.0), 6
                ),
                "mds_mean_displacement_from_baseline": round(
                    displacement.get(tf_id, 0.0), 6
                ),
                "mds_mean_displacement_magnitude_from_baseline": round(
                    displacement_magnitude.get(tf_id, 0.0), 6
                ),
            }
        )
    carto["timeframes"] = enriched
    timeframes_by_id = {str(tf["id"]).zfill(2): tf for tf in enriched}
    carto["temporal_buckets"] = [
        {
            "bucket_id": timeframes_by_id[tf_id]["bucket_id"],
            "display_label": timeframes_by_id[tf_id]["display_label"],
            "timestamp_range": timeframes_by_id[tf_id]["timestamp_range"],
            "representative_timeframe_id": tf_id,
            "raw_average_delay": timeframes_by_id[tf_id]["raw_average_delay"],
            "visual_intensity": timeframes_by_id[tf_id]["visual_intensity"],
            "animation_order": order,
        }
        for order, tf_id in enumerate(VISUAL_BUCKET_REPS)
        if tf_id in timeframes_by_id
    ]
    carto["visual_baseline"] = {
        "timeframe_id": VISUAL_BASELINE_TF,
        "label": "14:00",
        "method": "bounded_delay_signed_mds_layout",
        "intensity_metric": "normalized_raw_average_delay",
        "signed_displacement_metric": "mean_normalized_radial_mds_displacement_from_14:00",
        "delay_contrast_metric": "raw_average_delay_minus_14:00",
        "minimum_scale_delta": VISUAL_MIN_SCALE_DELTA,
        "maximum_scale_delta": VISUAL_MAX_SCALE_DELTA,
        "mds_residual_gain": VISUAL_MDS_RESIDUAL_GAIN,
        "maximum_mds_residual": VISUAL_MAX_RESIDUAL,
        "minimum_nonzero_intensity": VISUAL_MIN_NONZERO_INTENSITY,
    }
    carto["spatial_reference"] = states.get("spatial_reference")
    carto["street_map"] = states.get("street_map", {"crs": "EPSG:4326", "edges": []})
    return carto


def drop_warped_render_outlier_edges(carto: dict, max_dist: float) -> int:
    """Drop edges that become long visual rays after final layout warping."""
    if max_dist <= 0:
        return 0
    tf_ids = [str(tf["id"]).zfill(2) for tf in carto["timeframes"]]
    node_by_id = {str(node["id"]): node for node in carto["nodes"]}
    keep = []
    dropped = 0
    for edge in carto["edges"]:
        source = node_by_id.get(str(edge["source"]))
        target = node_by_id.get(str(edge["target"]))
        if source is None or target is None:
            dropped += 1
            continue
        edge_max = 0.0
        for tf in tf_ids:
            a = source["layouts"].get(tf)
            b = target["layouts"].get(tf)
            if not a or not b:
                continue
            edge_max = max(
                edge_max,
                float(np.hypot(float(a[0]) - float(b[0]), float(a[1]) - float(b[1]))),
            )
        if edge_max <= max_dist:
            keep.append(edge)
        else:
            dropped += 1
    carto["edges"] = keep
    return dropped


def largest_component_node_indices(net: dict) -> list[int]:
    idx = {str(n["id"]): i for i, n in enumerate(net["nodes"])}
    adj = [set() for _ in net["nodes"]]
    for e in net["edges"]:
        a = idx.get(str(e["source"]))
        b = idx.get(str(e["target"]))
        if a is None or b is None:
            continue
        adj[a].add(b)
        adj[b].add(a)

    seen = [False] * len(adj)
    largest: list[int] = []
    for i in range(len(adj)):
        if seen[i]:
            continue
        stack = [i]
        seen[i] = True
        comp: list[int] = []
        while stack:
            u = stack.pop()
            comp.append(u)
            for v in adj[u]:
                if not seen[v]:
                    seen[v] = True
                    stack.append(v)
        if len(comp) > len(largest):
            largest = comp
    return sorted(largest)


def main() -> None:
    parser = argparse.ArgumentParser(description="Export frontend cartogram JSON.")
    parser.add_argument("--city", default=config.DEFAULT_CITY)
    args = parser.parse_args()

    net = read_json(config.INTERIM / config.BUS_NETWORK)
    net.setdefault("city", args.city)
    hourly = read_json(config.INTERIM / config.HOURLY_EDGE_TIMES)
    anchors = read_json(config.INTERIM / config.ANCHORS)
    layouts_doc = read_json(config.PROCESSED / config.city_layouts(args.city))

    # Keep only edges whose endpoints resolve (matches matrix/network ordering).
    pairs, kept = edge_endpoints(net)
    net = {**net, "edges": [net["edges"][i] for i in kept]}

    tf_ids, times, free = time_arrays(net["edges"], hourly)
    cong = compute_congestion(times, free)

    layouts = {tf: np.array(layouts_doc["layouts"][tf], dtype=float) for tf in tf_ids}
    timeframes = layouts_doc["timeframes"]

    max_dist = float(config.MAX_RENDER_EDGE_LAYOUT_DIST)
    if max_dist > 0:
        keep_render_edges = []
        dropped = []
        for i, (a, b) in enumerate(pairs):
            edge_max = max(
                float(np.linalg.norm(layouts[tf][a] - layouts[tf][b])) for tf in tf_ids
            )
            if edge_max <= max_dist:
                keep_render_edges.append(i)
            else:
                dropped.append((net["edges"][i]["id"], edge_max))
        if dropped:
            print(
                f"dropping {len(dropped)} render outlier edges "
                f"(layout distance > {max_dist:.3f})"
            )
            net = {**net, "edges": [net["edges"][i] for i in keep_render_edges]}
            for tf in tf_ids:
                times[tf] = times[tf][keep_render_edges]
                cong[tf] = cong[tf][keep_render_edges]

    if config.KEEP_LARGEST_RENDER_COMPONENT:
        keep_nodes = largest_component_node_indices(net)
        if len(keep_nodes) < len(net["nodes"]):
            keep_ids = {net["nodes"][i]["id"] for i in keep_nodes}
            keep_edges = [
                i
                for i, e in enumerate(net["edges"])
                if e["source"] in keep_ids and e["target"] in keep_ids
            ]
            print(
                f"dropping {len(net['nodes']) - len(keep_nodes)} render nodes and "
                f"{len(net['edges']) - len(keep_edges)} render edges outside "
                "the largest component"
            )
            net = {
                **net,
                "nodes": [net["nodes"][i] for i in keep_nodes],
                "edges": [net["edges"][i] for i in keep_edges],
            }
            for tf in tf_ids:
                layouts[tf] = layouts[tf][keep_nodes]
                times[tf] = times[tf][keep_edges]
                cong[tf] = cong[tf][keep_edges]

    carto = build_cartogram(
        net=net,
        timeframes=timeframes,
        layouts=layouts,
        congestion=cong,
        anchor_ids=set(anchors.get("anchors", [])),
    )
    carto = attach_delay_states(carto, args.city)
    rail_network_path = config.INTERIM / config.TRAIN_NETWORK
    rail_delays_path = config.INTERIM / config.TRAIN_SEGMENT_DELAYS
    if rail_network_path.exists() and rail_delays_path.exists():
        carto = attach_rail_overlay(
            carto,
            read_json(rail_network_path),
            read_json(rail_delays_path),
            baseline_timeframe=VISUAL_BASELINE_TF,
        )
        summary = carto.get("network_summary", {})
        print(
            "attached rail overlay: "
            f"{summary.get('rail_lines', 0)} lines, "
            f"{summary.get('rail_nodes', 0)} stations, "
            f"{summary.get('rail_edges', 0)} segments"
        )
    warped_dropped = drop_warped_render_outlier_edges(
        carto,
        float(config.MAX_RENDER_EDGE_WARPED_LAYOUT_DIST),
    )
    if warped_dropped:
        print(
            f"dropping {warped_dropped} post-warp render outlier edges "
            f"(layout distance > {config.MAX_RENDER_EDGE_WARPED_LAYOUT_DIST:.3f})"
        )

    processed = write_json(config.PROCESSED / config.city_cartogram(args.city), carto)
    frontend = write_json(
        config.FRONTEND_DATA / config.city_cartogram(args.city), carto
    )
    print(f"wrote {processed}")
    print(
        f"wrote {frontend} "
        f"({len(carto['nodes'])} nodes, {len(carto['edges'])} edges, "
        f"{len(carto['timeframes'])} timeframes)"
    )


if __name__ == "__main__":
    main()
