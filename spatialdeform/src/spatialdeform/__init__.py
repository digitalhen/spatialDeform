"""Spatial deformation for cost-weighted geographic networks."""

from ._estimator import SpatialDeformer
from ._smacof import spatial_smacof

__all__ = ["SpatialDeformer", "spatial_smacof"]
__version__ = "0.1.0a1"
