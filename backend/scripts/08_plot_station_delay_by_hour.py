#!/usr/bin/env python3
"""Plot average delay by hour for the most delayed stations."""

from __future__ import annotations

import _bootstrap  # noqa: F401
import argparse
import csv
import html
import math
from pathlib import Path

from cartogram import config
from cartogram.io import read_json
from cartogram.station_delay import StationDelayRow, station_delay_rows, top_station_ids


COLORS = [
    "#2563eb", "#dc2626", "#16a34a", "#9333ea", "#ea580c", "#0891b2",
    "#be123c", "#4f46e5", "#65a30d", "#c026d3", "#0f766e", "#b45309",
]


def write_csv(path: Path, rows: list[StationDelayRow]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "station_id", "station_name", "hour", "label",
            "delay_seconds", "delay_minutes", "incident_edges",
        ])
        for row in rows:
            writer.writerow([
                row.station_id,
                row.station_name,
                row.hour,
                row.label,
                f"{row.delay_seconds:.2f}",
                f"{row.delay_minutes:.4f}",
                row.incident_edges,
            ])


def _nice_ceiling(value: float) -> float:
    if value <= 0:
        return 1.0
    magnitude = 10 ** math.floor(math.log10(value))
    scaled = value / magnitude
    for step in (1, 2, 5, 10):
        if scaled <= step:
            return step * magnitude
    return 10 * magnitude


def write_svg(path: Path, rows: list[StationDelayRow], station_ids: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    selected = [row for row in rows if row.station_id in set(station_ids)]
    hours = list(dict.fromkeys(row.hour for row in rows))
    labels = {row.hour: row.label for row in rows}
    names = {row.station_id: row.station_name for row in selected}
    values = {(row.station_id, row.hour): row.delay_minutes for row in selected}

    width, height = 1280, 760
    left, right, top, bottom = 88, 330, 70, 90
    plot_w = width - left - right
    plot_h = height - top - bottom
    max_delay = _nice_ceiling(max((row.delay_minutes for row in selected), default=1.0))

    def x(hour: str) -> float:
        if len(hours) == 1:
            return left + plot_w / 2
        return left + hours.index(hour) * plot_w / (len(hours) - 1)

    def y(value: float) -> float:
        return top + plot_h - (value / max_delay) * plot_h

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        '<style>text{font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif;fill:#111827}'
        '.muted{fill:#6b7280}.axis{stroke:#9ca3af}.grid{stroke:#e5e7eb}.line{fill:none;stroke-width:3}'
        '.dot{stroke:#fff;stroke-width:1.5}.legend{font-size:13px}.tick{font-size:12px}</style>',
        '<text x="88" y="36" font-size="24" font-weight="700">Average delay by hour and station</text>',
        '<text x="88" y="58" font-size="13" class="muted">Delay is minutes above each edge&#39;s fastest observed travel time; station values average touching edges.</text>',
    ]

    ticks = 5
    for i in range(ticks + 1):
        value = max_delay * i / ticks
        yy = y(value)
        parts.append(f'<line x1="{left}" y1="{yy:.1f}" x2="{width - right}" y2="{yy:.1f}" class="grid"/>')
        parts.append(f'<text x="{left - 12}" y="{yy + 4:.1f}" text-anchor="end" class="tick">{value:.1f}</text>')
    parts.append(f'<line x1="{left}" y1="{top}" x2="{left}" y2="{top + plot_h}" class="axis"/>')
    parts.append(f'<line x1="{left}" y1="{top + plot_h}" x2="{width - right}" y2="{top + plot_h}" class="axis"/>')
    parts.append(f'<text x="24" y="{top + plot_h / 2:.1f}" transform="rotate(-90 24 {top + plot_h / 2:.1f})" font-size="13" class="muted">Delay (minutes)</text>')

    for hour in hours:
        xx = x(hour)
        parts.append(f'<line x1="{xx:.1f}" y1="{top + plot_h}" x2="{xx:.1f}" y2="{top + plot_h + 6}" class="axis"/>')
        parts.append(f'<text x="{xx:.1f}" y="{top + plot_h + 28}" text-anchor="middle" class="tick">{html.escape(labels.get(hour, hour))}</text>')

    for idx, station_id in enumerate(station_ids):
        color = COLORS[idx % len(COLORS)]
        points = [(x(hour), y(values.get((station_id, hour), 0.0))) for hour in hours]
        path_d = " ".join(
            ("M" if i == 0 else "L") + f"{px:.1f},{py:.1f}"
            for i, (px, py) in enumerate(points)
        )
        parts.append(f'<path d="{path_d}" class="line" stroke="{color}"/>')
        for px, py in points:
            parts.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="4" class="dot" fill="{color}"/>')

        legend_y = top + 8 + idx * 26
        parts.append(f'<line x1="{width - right + 42}" y1="{legend_y:.1f}" x2="{width - right + 68}" y2="{legend_y:.1f}" stroke="{color}" stroke-width="3"/>')
        label = html.escape(names.get(station_id, station_id))
        parts.append(f'<text x="{width - right + 78}" y="{legend_y + 4:.1f}" class="legend">{label}</text>')

    parts.append("</svg>")
    path.write_text("\n".join(parts), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Create station delay CSV and SVG line chart.")
    parser.add_argument("--city", default=config.DEFAULT_CITY)
    parser.add_argument("--top", type=int, default=10, help="Number of stations to plot.")
    parser.add_argument("--rank-by", choices=["mean", "peak"], default="mean")
    parser.add_argument("--network", type=Path, default=config.INTERIM / config.BUS_NETWORK)
    parser.add_argument("--hourly", type=Path, default=config.INTERIM / config.HOURLY_EDGE_TIMES)
    parser.add_argument("--csv", type=Path, default=config.PROCESSED / "station-delay-by-hour.csv")
    parser.add_argument("--svg", type=Path, default=config.PROCESSED / "station-delay-by-hour.svg")
    args = parser.parse_args()

    net = read_json(args.network)
    hourly = read_json(args.hourly)
    rows = station_delay_rows(net, hourly)
    station_ids = top_station_ids(rows, args.top, args.rank_by)

    write_csv(args.csv, rows)
    write_svg(args.svg, rows, station_ids)

    print(f"wrote {args.csv} ({len(rows)} station-hour rows)")
    print(f"wrote {args.svg} ({len(station_ids)} stations ranked by {args.rank_by} delay)")
    for station_id in station_ids:
        station_rows = [row for row in rows if row.station_id == station_id]
        mean_delay = sum(row.delay_minutes for row in station_rows) / len(station_rows)
        peak = max(station_rows, key=lambda row: row.delay_minutes)
        print({
            "station": station_rows[0].station_name,
            "station_id": station_id,
            "mean_delay_min": round(mean_delay, 2),
            "peak_hour": peak.label,
            "peak_delay_min": round(peak.delay_minutes, 2),
        })


if __name__ == "__main__":
    main()
