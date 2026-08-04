import numpy as np
import pytest
from shapely.geometry import LineString, MultiLineString

from spatialdeform import SpatialDeformer
from spatialdeform._geometry import deform_geometry, make_displacement_transform


def test_geometry_endpoints_land_exactly_on_fitted_nodes(square_edges):
    model = SpatialDeformer(geo_weight=0.05).fit(square_edges)
    result = model.transform(square_edges)
    nodes = model.get_nodes().set_index("node_id")

    for _, edge in result.iterrows():
        assert np.allclose(
            edge.geometry.coords[0], nodes.loc[edge.source].geometry.coords[0]
        )
        assert np.allclose(
            edge.geometry.coords[-1], nodes.loc[edge.target].geometry.coords[0]
        )


def test_interior_vertices_receive_smooth_displacement(square_edges):
    model = SpatialDeformer(geo_weight=0.01).fit(square_edges)
    transformed = model.transform(square_edges)

    original_middle = np.asarray(square_edges.geometry.iloc[0].coords)[1]
    warped_middle = np.asarray(transformed.geometry.iloc[0].coords)[1]
    assert not np.allclose(original_middle, warped_middle)


def test_multilinestring_vertices_are_supported(square_edges):
    edges = square_edges.copy()
    edges.at[0, "geometry"] = MultiLineString(
        [[(0, 0), (0.5, 0.1)], [(0.5, 0.1), (1, 0)]]
    )

    result = SpatialDeformer().fit_transform(edges)

    assert result.geometry.iloc[0].geom_type == "MultiLineString"


def test_z_coordinates_are_preserved_during_deformation():
    line = LineString([(0, 0, 10), (1, 0, 20)])
    warped = deform_geometry(line, lambda coordinates: coordinates[:, :2] + [2, 3])

    assert np.asarray(warped.coords)[:, 2].tolist() == [10.0, 20.0]
    assert np.asarray(warped.coords)[:, :2].tolist() == [[2.0, 3.0], [3.0, 3.0]]


def test_single_neighbor_displacement_uses_nearest_node():
    transform = make_displacement_transform(
        np.array([[0.0, 0.0], [10.0, 0.0]]),
        np.array([[1.0, 2.0], [13.0, 4.0]]),
        n_neighbors=1,
        power=2.0,
    )

    result = transform(np.array([[0.0, 0.0], [9.0, 0.0]]))

    assert np.allclose(result, [[1.0, 2.0], [12.0, 4.0]])


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"n_neighbors": 0, "power": 2.0}, "n_neighbors"),
        ({"n_neighbors": 1, "power": 0.0}, "displacement_power"),
    ],
)
def test_displacement_configuration_is_validated(kwargs, message):
    with pytest.raises(ValueError, match=message):
        make_displacement_transform(
            np.array([[0.0, 0.0]]), np.array([[1.0, 1.0]]), **kwargs
        )
