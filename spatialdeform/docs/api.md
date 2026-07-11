# API reference

The primary public API is the scikit-learn-compatible estimator.

::: spatialdeform.SpatialDeformer
    options:
      show_bases: true
      show_root_full_path: false
      show_signature_annotations: true

## Low-level constrained SMACOF

Large pipelines that already compute their own dissimilarity matrices can use
the same optimization core directly. This is how the repository's landmark
street-network pipeline shares SpatialDeform without constructing an
infeasible all-pairs matrix for every one of its 19,000+ nodes.

::: spatialdeform.spatial_smacof
    options:
      show_root_full_path: false
      show_signature_annotations: true

::: spatialdeform.rust_available
    options:
      show_root_full_path: false

## Fitted-state conventions

Calling `fit` replaces all learned attributes. Constructor parameters remain
unchanged, so `sklearn.base.clone` returns an unfitted estimator with the same
configuration.

```python
from sklearn.base import clone

configured = SpatialDeformer(geo_weight=0.2, backend="mds")
fresh = clone(configured)

assert fresh.get_params() == configured.get_params()
```

`transform` and `get_nodes` call scikit-learn’s fitted-state validation and
raise `NotFittedError` when used before `fit`.
