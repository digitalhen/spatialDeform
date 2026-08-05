import geopandas as gpd
import numpy as np
import pytest
from shapely.geometry import LineString


@pytest.fixture
def square_edges():
    """Small connected network with one curved edge and one diagonal."""
    return gpd.GeoDataFrame(
        {
            "source": ["a", "b", "c", "d", "a"],
            "target": ["b", "c", "d", "a", "c"],
            "travel_cost": [1.0, 4.0, 1.0, 1.0, np.sqrt(2.0)],
            "label": ["ab", "bc", "cd", "da", "ac"],
        },
        geometry=[
            LineString([(0, 0), (0.5, 0.1), (1, 0)]),
            LineString([(1, 0), (1, 1)]),
            LineString([(1, 1), (0, 1)]),
            LineString([(0, 1), (0, 0)]),
            LineString([(0, 0), (1, 1)]),
        ],
        crs="EPSG:3857",
    )
