"""Spatial deformation for cost-weighted geographic networks."""

from ._estimator import SpatialDeformer
from ._smacof import rust_available, spatial_smacof

__all__ = ["SpatialDeformer", "rust_available", "spatial_smacof"]
__version__ = "0.1.0a1"
