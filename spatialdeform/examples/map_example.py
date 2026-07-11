"""Generate the documentation's missing-cost map example."""

from pathlib import Path

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from shapely.geometry import LineString

from spatialdeform import SpatialDeformer


def make_edges() -> gpd.GeoDataFrame:
    """Return a small projected network with two missing travel times."""
    nodes = {
        "A": (0, 0),
        "B": (900, 80),
        "C": (1850, 0),
        "D": (50, 900),
        "E": (950, 1050),
        "F": (1900, 900),
    }
    pairs = [
        ("A", "B"),
        ("B", "C"),
        ("A", "D"),
        ("B", "E"),
        ("C", "F"),
        ("D", "E"),
        ("E", "F"),
        ("A", "E"),
    ]
    return gpd.GeoDataFrame(
        {
            "source": [source for source, _ in pairs],
            "target": [target for _, target in pairs],
            "road_class": [
                "local",
                "local",
                "local",
                "arterial",
                "service",
                "arterial",
                "arterial",
                "local",
            ],
            "travel_time_s": [75.0, np.nan, 90.0, 210.0, np.nan, 110.0, 105.0, 95.0],
        },
        geometry=[
            LineString([nodes[source], nodes[target]]) for source, target in pairs
        ],
        crs="EPSG:27700",
    )


def main() -> None:
    edges = make_edges()
    model = SpatialDeformer(
        cost="travel_time_s",
        missing_cost="median",
        impute_by="road_class",
        geo_weight=0.08,
    )
    deformed = model.fit_transform(edges)
    imputed = edges.index.isin(model.imputed_edges_)

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.8), facecolor="#fffaf5")
    for axis, frame, title in zip(
        axes,
        [edges, deformed],
        ["Geographic network", "Travel-time deformation"],
        strict=True,
    ):
        axis.set_facecolor("#fffaf5")
        frame.loc[~imputed].plot(ax=axis, color="#64748b", linewidth=3)
        frame.loc[imputed].plot(ax=axis, color="#f97316", linewidth=4)
        axis.set_title(title, fontweight="bold", pad=12)
        axis.set_aspect("equal")
        axis.set_axis_off()

    legend = [
        Line2D([0], [0], color="#64748b", lw=3, label="Observed travel cost"),
        Line2D([0], [0], color="#f97316", lw=4, label="Imputed travel cost"),
    ]
    figure.legend(handles=legend, loc="lower center", ncol=2, frameon=False)
    figure.suptitle("SpatialDeform keeps missing-cost decisions visible", fontsize=15)
    figure.tight_layout(rect=(0, 0.08, 1, 0.93))

    output = Path(__file__).parents[1] / "docs" / "assets" / "map-example.svg"
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, format="svg", bbox_inches="tight")
    svg = output.read_text(encoding="utf-8")
    output.write_text(
        "\n".join(line.rstrip() for line in svg.splitlines()) + "\n",
        encoding="utf-8",
    )
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
