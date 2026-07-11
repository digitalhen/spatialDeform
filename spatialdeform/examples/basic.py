"""Minimal in-memory spatialdeform example."""

import geopandas as gpd
from shapely.geometry import LineString

from spatialdeform import SpatialDeformer


edges = gpd.GeoDataFrame(
    {
        "source": ["a", "b", "c", "d", "a"],
        "target": ["b", "c", "d", "a", "c"],
        "travel_time": [1.0, 3.0, 1.0, 1.0, 1.4],
    },
    geometry=[
        LineString([(0, 0), (1, 0)]),
        LineString([(1, 0), (1, 1)]),
        LineString([(1, 1), (0, 1)]),
        LineString([(0, 1), (0, 0)]),
        LineString([(0, 0), (1, 1)]),
    ],
    crs="EPSG:3857",
)

model = SpatialDeformer(cost="travel_time", geo_weight=0.05)
warped = model.fit_transform(edges)

print(warped)
print(model.get_nodes())
