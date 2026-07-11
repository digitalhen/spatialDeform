# Input data

## Edge table contract

`SpatialDeformer.fit(X, y=None)` expects `X` to be a non-empty
`geopandas.GeoDataFrame` with LineString or MultiLineString geometry.

Required information:

1. a geometry for every edge;
2. a positive finite travel cost for every edge;
3. a way to identify the source and target node.

### Explicit node identifiers

The recommended form contains `source` and `target` columns:

| source | target | travel_time_s | geometry |
| --- | --- | ---: | --- |
| `A` | `B` | 74.2 | `LINESTRING (…)` |
| `B` | `C` | 105.0 | `LINESTRING (…)` |

```python
model = SpatialDeformer(
    source="source",
    target="target",
    cost="travel_time_s",
)
```

Identifiers may be strings, integers, or any hashable scalar. Geometry order is
assumed to run from source to target.

### Geometry endpoint inference

If endpoint columns are unavailable, use geometry coordinates as node IDs:

```python
model = SpatialDeformer(
    source=None,
    target=None,
    cost="travel_time_s",
    node_precision=9,
)
```

Coordinates are rounded to `node_precision` decimal places before matching.
Lines that should connect must therefore share endpoints after rounding.

!!! warning "Snapping is not topology repair"

    `node_precision` handles small floating-point differences. It does not snap
    visibly separated lines, split crossings, or create missing junctions. Clean
    the network with an appropriate GIS topology workflow first.

## Travel costs

Costs can represent time, generalized cost, distance, energy, or another
positive additive quantity. Shortest paths sum edge costs.

Invalid values raise a `ValueError`:

- zero or negative costs;
- NaN or infinity;
- an array whose length differs from `len(X)`.

For asymmetric networks, set `directed=True`. A Euclidean embedding is
necessarily symmetric, so reciprocal path costs are combined using
`directed_policy="mean"`, `"min"`, or `"max"`.

## Connected components

One estimator currently accepts one connected component. Disconnected input
raises an actionable error rather than silently inventing distances.

```python
component_models = {}
outputs = []

for component_id, component_edges in split_connected_components(edges):
    model = SpatialDeformer(cost="travel_time_s")
    outputs.append(model.fit_transform(component_edges))
    component_models[component_id] = model
```

This keeps component placement an explicit cartographic decision.

## CRS rules

| Input CRS | Behavior |
| --- | --- |
| projected | optimized directly in that CRS |
| geographic and `auto_project=True` | estimated UTM working CRS, then restored |
| geographic and `auto_project=False` | rejected |
| absent | coordinates treated as planar unitless values |

Use a local projected CRS when a network crosses UTM zones, spans a continent,
or requires a specific datum.

## Geometry deformation

Graph nodes move exactly to their fitted embedding coordinates. Interior line
vertices use inverse-distance weighted node displacement:

\[
\Delta(p)=\frac{\sum_{i\in N_k(p)} d(p,i)^{-q}\Delta_i}
{\sum_{i\in N_k(p)} d(p,i)^{-q}}
\]

where `n_neighbors` is \(k\) and `displacement_power` is \(q\). Larger powers
make nearby nodes dominate more strongly.

Z coordinates are retained while X/Y are deformed.

