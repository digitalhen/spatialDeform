# Manhattan sparse full-network cartogram experiment

This experiment asks whether independently fitted travel-time cartograms form
a useful low-dimensional representation of recurring Manhattan accessibility.
It is deliberately separate from the generic `spatialdeform` package.

## Data and canonical week

The active input is the coordinate-bearing Kaggle NYC Taxi Trip Duration
`train.csv`: 1,458,644 trips from 1 January through 30 June 2016. The companion
`test.csv` covers the same dates but has no observed trip duration, so it is
excluded. This is a six-month sample, not the complete 2016 TLC year.

Trips with durations outside 60–10,800 seconds are removed. Pickup and drop-off
must both fall inside one cached OSM Manhattan administrative polygon. The
final preparation retained 1,225,140 trips. Both coordinates are projected and
snapped to their nearest nodes in the frozen 4,633-node Manhattan OSM `drive`
graph.

Each trip enters one of 168 independent states:

$$
t = \operatorname{weekday}(pickup) \times 24 + \operatorname{hour}(pickup).
$$

For each directed node pair, repeated trip durations are aggregated by their
median. Reciprocal directions are then combined because the two-dimensional
deformation has symmetric Euclidean distances. If $m_{ij,t}$ and $n_{ij,t}$
are the directed median and count, the symmetric value is

$$
T_{ij,t}
=
\frac{n_{ij,t}m_{ij,t}+n_{ji,t}m_{ji,t}}
{n_{ij,t}+n_{ji,t}}.
$$

## Sparse metric construction

The baseline $d^G_{ij}$ is shortest-path distance on the road graph using OSM
edge length. A global reference speed is the median of
$d^G_{ij}/T_{ij}$ over unique routed observations; the current run estimated
4.007 m/s. This converts observed durations to distance-scale targets.

To prevent sparse, low-count or extreme observations from tearing the graph,
the raw impedance ratio

$$
r_{ij,t}=\frac{T_{ij,t}v_{ref}}{d^G_{ij}}
$$

is clipped at globally fitted 1st/99th percentiles (0.384–3.925 in the final
run) and shrunk toward the network baseline:

$$
c_{ij,t}=\frac{n_{ij,t}}{n_{ij,t}+3},
\qquad
D_{ij,t}=d^G_{ij}
\left[1+c_{ij,t}\left(\operatorname{clip}(r_{ij,t})-1\right)\right].
$$

The same $c_{ij,t}$ is the observation confidence. Missing node pairs stay
missing; no dense $N\times N$ OD matrix is imputed. Network edges supply local
geometric constraints for all nodes.

## Deformation objective

For geographic coordinates $X$ and deformed coordinates $Z_t$, the sparse
solver minimizes

$$
\begin{aligned}
\mathcal L_t(Z_t)
={}&
\sum_{(i,j)\in\Omega_t}w_{ij,t}
\left(\lVert z_{i,t}-z_{j,t}\rVert-D_{ij,t}\right)^2 \\
&+\lambda_E\sum_{(i,j)\in E}
\left(\lVert z_{i,t}-z_{j,t}\rVert-d^G_{ij}\right)^2 \\
&+\lambda_S\sum_{(i,j)\in E}
\left\lVert(z_{i,t}-x_i)-(z_{j,t}-x_j)\right\rVert^2 \\
&+\lambda_G\sum_i\lVert z_{i,t}-x_i\rVert^2.
\end{aligned}
$$

The selected strong-deformation setting is
$\lambda_E=2$, $\lambda_S=6$, and $\lambda_G=0.01$. The additional terms
encourage the result to remain anchored to the original geography and
discourage implausible local distortion of the street network.

There is no temporal term:

$$
\lambda_T=0.
$$

All 168 states start independently from the same geography. Consecutive-hour
similarity is reported only after fitting.

## Calibration

Observation preprocessing was fixed at prior count 3 and 1st/99th clipping.
Twenty parameter combinations were evaluated on 35 states: 00:00, 08:00,
13:00, 18:00 and 22:00 on every weekday. Candidates had to satisfy all of:

- mean displacement 350–450 m;
- mean local displacement roughness no greater than 35 m and 90th percentile
  no greater than 45 m;
- edge-length RMSE no greater than 35 m;
- observation NRMSE no greater than 13%;
- finite output and convergence before 300 iterations.

The selected $(2,6,0.01)$ candidate produced 400.6 m sampled displacement,
29.2 m local roughness, 31.5 m edge RMSE and 10.1% observation NRMSE. Across
the complete week it produced 378.2 m mean displacement and 26.4 m mean local
roughness. Every state converged; the maximum was 121 iterations.

## HDBSCAN EOM regimes

HDBSCAN uses excess-of-mass selection with `min_cluster_size=6` and
`min_samples=3`. Noise is excluded from cluster-mean maps. EOM selected 10 raw,
4 RMS-normalised and 7 Procrustes clusters, with 31, 6 and 49 noise states
respectively. The RMS-normalised result gives the clearest temporal partition:

- daytime, dominated by 09:00–18:00: 83 states;
- night, dominated by 00:00–04:00 and 21:00–23:00: 66 states;
- a 06:00 transition: 7 states;
- a 05:00 transition: 6 states.

For the undeformed context map, let $m_v$ be the median of the sparse hourly OD
pair medians incident to node $v$:

$$
m_v = \operatorname{median}\left\{
T^{\mathrm{obs}}_{ij,t}/60 : v\in\{i,j\}
\right\}.
$$

Road edge $(u,v)$ is coloured by the median of $m_u$ and $m_v$ when at least one
endpoint has observations. This gives 99.3% edge coverage. It is an endpoint
context statistic and must not be interpreted as directly observed travel time
along the individual road segment.

## Reading the PCA animations

The moving-geometry and displacement-vector GIFs encode the same PCA mode cycle.
The former shows the resulting map shape over a faint geographic baseline; the
latter fixes the network and exposes movement direction with spatially sampled
arrows. Sampling declutters the figure and does not alter the full-node fit.

The component sign is arbitrary: blue and red vector phases are opposite ends of
one statistical axis, not negative and positive travel time. In the geometry GIF,
blue roads contract and red roads expand relative to the fixed baseline.

Visually, PC1 is a broad longitudinal pattern in both the raw and RMS-normalised
rows, showing that the dominant morphology persists after overall magnitude is
removed. PC2 introduces differential movement and bending between parts of the
island. PC3 is more localised around transitions between the central, lower and
upper network. Procrustes distributes variance more broadly and emphasises
internal bending after translation, rotation and isotropic scale are removed.
These are spatial descriptions of PCA modes, not causal neighbourhood claims.

## Reproduction

Install the experiment dependencies and run from the repository root:

```bash
uv sync --project spatialdeform --group experiment

# Optional sensitivity workflow: prepare first, then rerun the registered grid.
uv run --project spatialdeform python -m \
  experiments.nyc_taxi_2016.run_experiment prepare \
  --input /path/to/train.csv
uv run --project spatialdeform python -m \
  experiments.nyc_taxi_2016.run_experiment calibrate

# Rebuild observations, fit all 168 states and refresh every final figure.
uv run --project spatialdeform python -m \
  experiments.nyc_taxi_2016.run_experiment all \
  --input /path/to/train.csv
```

The staged alternatives are `prepare`, `calibrate`, `fit`, and `render`.
Rendering validates the run fingerprint and refuses to combine a changed
configuration, graph or observation file with stale fitted coordinates.

## Canonical outputs

Outputs are written under `output/sparse_analysis/`:

- `full_network_168.gif`: final deformation animation; edge colour is the mean
  endpoint displacement from the geographic baseline in metres;
- `original_network.png`: undeformed Manhattan drive graph. Edge colour is the
  median of the node-level OD-pair median durations associated with its endpoints;
  this is a spatial context statistic, not an observed road-segment travel time;
- `pca_3x3_moving_geometry.gif`: three representations by their first three
  components, with deformed roads moving over a faint fixed geographic baseline;
  one symmetric colour scale shows signed edge-length change;
- `pca_3x3_displacement_vectors.gif`: the same synchronized mode cycle on a
  fixed network, using spatially sampled node-displacement arrows. Blue arrows
  indicate the negative mode and red arrows the positive mode. Arrow lengths use
  a labelled 1.25× display gain for legibility;
- `pca_variance_comparison.png`: component and cumulative explained variance;
- `hdbscan_EOM_168_temporal_calendars.png`: post-fit temporal distribution of
  persistent HDBSCAN EOM clusters;
- `hdbscan_3x3_cluster_means.png`: three largest non-noise clusters for each
  representation;
- `rms_normalized_hdbscan_eom_2x2.png`: the four non-noise RMS-normalised EOM
  regimes, using signed edge-length change;
- `raw_displacement_hdbscan_eom_grid.png`: every non-noise raw EOM cluster.

The immutable content-addressed run manifest records the input, graph,
observations, parameters, package versions, diagnostics and output hashes.
