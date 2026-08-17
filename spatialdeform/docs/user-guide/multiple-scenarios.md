# Multiple scenarios

Hourly travel times, disruption states, and before/after interventions should
share one cost-to-map scale. Otherwise `scale="auto"` independently normalizes
each state and hides uniform expansion or contraction.

## Reuse the reference scale

```python
from spatialdeform import SpatialDeformer

reference = SpatialDeformer(
    cost="free_flow_s",
    geo_weight=0.1,
).fit(edges)

models = {}
warped = {}

for column in ["morning_s", "midday_s", "evening_s"]:
    model = SpatialDeformer(
        cost=column,
        scale=reference.scale_,
        geo_weight=0.1,
    )
    warped[column] = model.fit_transform(edges)
    models[column] = model
```

If every edge becomes 50% slower, its target graph distances are now 50%
larger in the shared coordinate frame.

## Keep topology and ordering fixed

For meaningful animation:

- use the same edge rows in the same order;
- keep source and target IDs stable;
- use the same CRS;
- keep estimator hyperparameters constant except for `cost`/`y`;
- reuse the reference `scale_`.

Validate these conditions before fitting a batch.

## Temporal smoothing

The current standalone estimator fits each scenario independently. For smooth
animation, interpolate the resulting node displacement arrays or use the
application pipeline’s temporally regularized landmark solver.

Linear interpolation between two fitted states is straightforward:

```python
alpha = 0.25
xy = (1 - alpha) * models["morning_s"].embedding_ + alpha * models[
    "midday_s"
].embedding_
```

For many scenarios, align state embeddings to a shared reference or use a
non-zero geographic penalty so every fit remains in the same absolute frame.

## Comparing diagnostics

```python
for name, model in models.items():
    mean_displacement = (
        ((model.embedding_ - model.geographic_coordinates_) ** 2).sum(axis=1) ** 0.5
    ).mean()
    print(name, model.normalized_stress_, mean_displacement)
```

Track both stress and displacement. A state with low stress but enormous
movement may be unsuitable for a recognizable map.


## Free the overall scale (`geo_anchor`)

Sharing a scale (above) makes the *target* distances grow when the network
slows, but the geographic anchor still pulls every node back toward its
original position — so a large `geo_weight` fights the very expansion you want
to show. The two goals collide: raise `geo_weight` to keep the map recognizable
and you suppress the breathing; lower it to let the map breathe and the shape
wanders.

`geo_anchor="similarity"` breaks the tension. It anchors toward the best
*uniformly-scaled* copy of the reference — the scale is re-estimated by
Procrustes each iteration — so only **shape** distortion is penalized while
growing or shrinking the map as a whole is free.

```python
model = SpatialDeformer(
    cost="night_s",
    scale=reference.scale_,   # shared cost->map scale
    geo_weight=0.3,           # hold the shape firmly...
    geo_anchor="similarity",  # ...but let the whole map inflate
)
```

Prefer it whenever the change in overall scale between scenarios is itself the
signal:

- a transit network that inflates overnight (long waits stretch every journey);
- a road network whose costs are near scale-proportional to geography, where a
  rigid anchor cancels a real, uniform expansion (e.g. a 13% slowdown showing up
  as under 1% of map growth) instead of exhibiting it.

The default, `geo_anchor="rigid"`, keeps the original behavior: a uniform
expansion is penalized as heavily as any other displacement.
