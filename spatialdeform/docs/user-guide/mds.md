# Spatially constrained MDS

The MDS backend uses weighted metric multidimensional scaling (MDS) with
geographic regularisation. Rather than the double-centering/eigendecomposition
used by classical MDS, it minimizes metric stress with regularised SMACOF.
This lets observed travel-time pairs, road edges, and reference coordinates
enter the same per-time objective.

!!! note "Classical versus metric MDS"

    “Classical MDS” normally refers to the Torgerson–Gower solution, which
    minimizes *strain*. SpatialDeform's `backend="mds"` minimizes weighted
    *stress*. The `backend="isomap"` implementation uses classical scaling
    after computing graph shortest-path distances.

## Objective

For time \(t\), let:

- \(x_i\in\mathbb{R}^2\) be the geographic coordinate of node \(i\);
- \(z_{i,t}\in\mathbb{R}^2\) be its deformed coordinate;
- \(\Omega_t\) be the observed travel-time pairs at time \(t\);
- \(D_{ij,t}\) and \(w_{ij,t}\) be an observed pair's target distance and
  weight;
- \(E\) be the road-edge set; and
- \(d^G_{ij}=\lVert x_i-x_j\rVert_2\) be the geographic length of road edge
  \((i,j)\).

The per-time objective is:

\[
\boxed{
\begin{aligned}
\mathcal{L}_t(Z_t) ={}&
\underbrace{\sum_{(i,j)\in\Omega_t} w_{ij,t}
\left(\lVert z_{i,t}-z_{j,t}\rVert_2-D_{ij,t}\right)^2}_{
\text{travel-time fit}} \\[4pt]
&+ \lambda_E
\underbrace{\sum_{(i,j)\in E}
\left(\lVert z_{i,t}-z_{j,t}\rVert_2-d^G_{ij}\right)^2}_{
\text{road-edge preservation}} \\[4pt]
&+ \lambda_S
\underbrace{\sum_{(i,j)\in E}
\left\|(z_{i,t}-x_i)-(z_{j,t}-x_j)\right\|_2^2}_{
\text{neighbouring-displacement smoothness}} \\[4pt]
&+ \lambda_G
\underbrace{\sum_i\lVert z_{i,t}-x_i\rVert_2^2}_{
\text{geographic anchoring}}.
\end{aligned}
}
\]

Unobserved pairs are absent from \(\Omega_t\): the objective does not impute
them or construct a dense all-pairs matrix. Road edges are deliberately
separate from those observations. They retain local network structure even
when an edge has no direct travel-time observation.

The four labels identify distinct roles:

- **Travel-time fit** makes the deformation represent observed travel times.
- **Road-edge preservation** keeps each baseline road edge close to its
  geographic length.
- **Neighbouring-displacement smoothness** keeps the displacement vectors of
  adjacent road nodes similar, rather than directly constraining their final
  locations.
- **Geographic anchoring** keeps the result recognizable and fixes otherwise
  ambiguous translation, rotation, and orientation.

`fit_sparse` exposes these controls as `edge_weight` for \(\lambda_E\),
`displacement_smooth_weight` for \(\lambda_S\), and `geo_weight` for
\(\lambda_G\). The optional `weight` column in `observations` supplies
\(w_{ij,t}\). The all-pairs `fit` interface obtains \(\Omega_t\) from the
finite graph shortest-path distances; `fit_sparse` is the appropriate
interface when observations are explicitly sparse.

## Spatial pair weights

For the all-pairs `fit` interface, pair weights depend on geographic distance
\(d^G_{ij}\), not on changing deformed coordinates:

\[
w_{ij}=
\begin{cases}
1,
& \text{uniform},\\[3pt]
\exp\!\left[-\frac{1}{2}\left(\frac{d^G_{ij}}{b}\right)^2\right],
& \text{Gaussian},\\[6pt]
\left(1+\frac{d^G_{ij}}{b}\right)^{-1},
& \text{inverse}.
\end{cases}
\]

Here \(b\) is `spatial_bandwidth` in working-CRS units. If omitted, the median
positive geographic pair distance is used. Gaussian weighting concentrates the
travel-time fit on nearby node pairs; inverse weighting has a longer tail.

| Value | Weight | Cartographic effect |
| --- | --- | --- |
| `uniform` | \(1\) | every pair contributes equally |
| `gaussian` | \(\exp[-\tfrac12(d^G_{ij}/b)^2]\) | strongest local emphasis |
| `inverse` | \((1+d^G_{ij}/b)^{-1}\) | local emphasis with a longer tail |

```python
local_model = SpatialDeformer(
    backend="mds",
    spatial_weight="gaussian",
    spatial_bandwidth=5_000,  # metres in a metric CRS
    geo_weight=0.1,
)
```

## Cost-to-map scale

With `scale="auto"`, the all-pairs interface resolves a cost-to-map scale
before optimization by an unweighted least-squares fit from travel costs to
geographic distances. Reuse a fixed `scale_` to retain global contraction and
expansion across time periods; see [Multiple scenarios](multiple-scenarios.md).

## Optimisation

SMACOF handles the travel-time fit and road-edge preservation terms as weighted
metric-distance constraints. The neighbouring-displacement smoothness term is
a graph-Laplacian penalty on \(Z_t-X\), while geographic anchoring is a
quadratic coordinate penalty. The solver starts at the geographic coordinates.

Iterations stop when relative metric-stress change falls below `tol` or when
`max_iter` is reached. A tiny numerical ridge makes the linear system stable.
When geographic anchoring is zero, a distance-only objective is
translation-invariant, so the implementation recentres the configuration.

## Reading stress

`stress_` reports the metric-distance part of the objective: travel-time fit
plus road-edge preservation. It excludes neighbouring-displacement smoothness
and geographic anchoring. `normalized_stress_` divides that value by the
weighted squared target distances, making comparisons on the same network more
useful.

The estimator’s `score()` returns negative normalized stress so that higher is
better, following scikit-learn model-selection convention. Stress alone does
not measure geographic readability, line crossing, or topological ambiguity;
always inspect the result.
