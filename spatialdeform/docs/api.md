# API reference

The primary public API is the scikit-learn-compatible estimator.

::: spatialdeform.SpatialDeformer
    options:
      show_bases: true
      show_root_full_path: false
      show_signature_annotations: true

## Low-level constrained SMACOF

Pipelines that already compute a dense dissimilarity matrix can use the same
optimization core directly. For the per-time sparse MDS objective, including
road-edge preservation and neighbouring-displacement smoothness, use
`SpatialDeformer.fit_sparse`.

::: spatialdeform.spatial_smacof
    options:
      show_root_full_path: false
      show_signature_annotations: true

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
