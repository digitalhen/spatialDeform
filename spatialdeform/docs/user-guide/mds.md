# MDS backend

The default backend uses weighted metric multidimensional scaling with a
geographic anchoring penalty.

## Objective

For original geographic coordinates \(G_i\), deformed coordinates \(X_i\),
graph costs \(T_{ij}\), and cost-to-map scale \(s\), SpatialDeform minimizes:

\[
\mathcal{L}(X)=
\sum_{i<j} w_{ij}\left(\lVert X_i-X_j\rVert-sT_{ij}\right)^2
+\lambda_{geo}\sum_i\lVert X_i-G_i\rVert^2
\]

The first term asks visual distance to represent shortest-path travel cost. The
second keeps the result recognizable and fixes the absolute coordinate frame.

Optimization uses a regularized SMACOF majorization update. It begins from the
geographic coordinates and stops when relative stress change falls below `tol`
or `max_iter` is reached.

## Geographic regularization

`geo_weight` controls the balance:

```python
flexible = SpatialDeformer(geo_weight=0.01)
balanced = SpatialDeformer(geo_weight=0.1)
conservative = SpatialDeformer(geo_weight=1.0)
```

- Smaller values prioritize travel-cost fidelity and allow greater distortion.
- Larger values preserve geography but leave more residual stress.
- `0` removes the geographic penalty; the implementation still centers the
  solution, but rotation and orientation are less meaningful cartographically.

Tune this parameter according to the intended interpretation, not only the
smallest stress.

## Spatial pair weighting

`spatial_weight` determines which node pairs dominate stress:

| Value | Weight | Use case |
| --- | --- | --- |
| `uniform` | all pairs equal | global travel-time cartogram |
| `gaussian` | \(e^{-\frac12(d/b)^2}\) | prioritize local structure smoothly |
| `inverse` | \((1+d/b)^{-1}\) | local emphasis with a longer tail |

For Gaussian or inverse weighting, `spatial_bandwidth` is expressed in working
CRS units. If omitted, the median non-zero geographic node distance is used.

```python
local_model = SpatialDeformer(
    spatial_weight="gaussian",
    spatial_bandwidth=5_000,  # metres in a metric CRS
)
```

## Reading stress

`stress_` is the raw weighted sum of squared distance residuals.
`normalized_stress_` divides it by weighted squared target distances, making it
more useful when comparing hyperparameters on the same network.

The estimator’s `score()` returns negative normalized stress so that higher is
better, following scikit-learn model-selection convention.

```python
for weight in (0.01, 0.1, 1.0):
    model = SpatialDeformer(geo_weight=weight).fit(edges)
    print(weight, model.normalized_stress_, model.score())
```

Stress alone does not measure geographic readability, line crossing, or
topological ambiguity. Always inspect the result.

## Scaling cost units

`scale="auto"` fits a least-squares conversion from graph costs to geographic
pair distances. This removes arbitrary units such as seconds versus minutes.

Automatic scale is ideal for a single scenario, but it normalizes away uniform
global slowdowns. Reuse a fixed scale to compare scenarios; see
[Multiple scenarios](multiple-scenarios.md).

