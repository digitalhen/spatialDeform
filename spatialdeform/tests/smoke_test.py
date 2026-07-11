import geopandas as gpd
from shapely.geometry import LineString

from spatialdeform import SpatialDeformer


edges = gpd.GeoDataFrame(
    {"travel_cost": [1.0, 1.0, 1.5]},
    geometry=[
        LineString([(0, 0), (1, 0)]),
        LineString([(1, 0), (1, 1)]),
        LineString([(0, 0), (1, 1)]),
    ],
    crs="EPSG:3857",
)

result = SpatialDeformer(source=None, target=None).fit_transform(edges)
assert len(result) == 3
