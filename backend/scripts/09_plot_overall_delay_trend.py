#!/usr/bin/env python3
"""Plot the overall station-delay trend with Seaborn."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import seaborn as sns
from matplotlib import pyplot as plt

from cartogram import config


def build_summary(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["hour_num"] = df["hour"].astype(int)
    grouped = (
        df.groupby(["hour", "label", "hour_num"], as_index=False)
        .agg(
            mean_delay_minutes=("delay_minutes", "mean"),
            median_delay_minutes=("delay_minutes", "median"),
            p90_delay_minutes=("delay_minutes", lambda s: s.quantile(0.9)),
            station_count=("station_id", "nunique"),
        )
        .sort_values("hour_num")
    )
    return grouped


def plot_trend(summary: pd.DataFrame, out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="talk")
    fig, ax = plt.subplots(figsize=(11, 6.5))

    sns.lineplot(
        data=summary,
        x="label",
        y="mean_delay_minutes",
        marker="o",
        linewidth=2.6,
        markersize=8,
        color="#2563eb",
        ax=ax,
    )

    ax.fill_between(
        summary["label"],
        summary["median_delay_minutes"],
        summary["p90_delay_minutes"],
        color="#93c5fd",
        alpha=0.28,
        label="Median to p90 range",
    )
    ax.set_title("Overall delay trend by hour")
    ax.set_xlabel("Hour")
    ax.set_ylabel("Average station delay (minutes)")
    ax.legend(loc="upper left", frameon=False)
    sns.despine(fig=fig, ax=ax)
    fig.tight_layout()
    fig.savefig(out, dpi=180)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Create an overall Seaborn delay trend chart.")
    parser.add_argument("--input", type=Path, default=config.PROCESSED / "station-delay-by-hour.csv")
    parser.add_argument("--csv", type=Path, default=config.PROCESSED / "overall-delay-trend.csv")
    parser.add_argument("--png", type=Path, default=config.PROCESSED / "overall-delay-trend.png")
    args = parser.parse_args()

    df = pd.read_csv(args.input)
    summary = build_summary(df)
    args.csv.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(args.csv, index=False)
    plot_trend(summary, args.png)

    first = summary.iloc[0]
    last = summary.iloc[-1]
    peak = summary.loc[summary["mean_delay_minutes"].idxmax()]
    low = summary.loc[summary["mean_delay_minutes"].idxmin()]
    change = last["mean_delay_minutes"] - first["mean_delay_minutes"]

    print(f"wrote {args.csv}")
    print(f"wrote {args.png}")
    print({
        "start_hour": first["label"],
        "start_mean_delay_min": round(float(first["mean_delay_minutes"]), 4),
        "end_hour": last["label"],
        "end_mean_delay_min": round(float(last["mean_delay_minutes"]), 4),
        "net_change_min": round(float(change), 4),
        "peak_hour": peak["label"],
        "peak_mean_delay_min": round(float(peak["mean_delay_minutes"]), 4),
        "lowest_hour": low["label"],
        "lowest_mean_delay_min": round(float(low["mean_delay_minutes"]), 4),
    })


if __name__ == "__main__":
    main()
