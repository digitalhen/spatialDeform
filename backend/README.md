# Travel-time cartogram — backend

Generates the static JSON the frontend renders. A bus network graph + hourly
edge travel times are turned into per-timeframe node positions via a
geographically-regularised, temporally-smoothed MDS, so visual distance ≈ travel
time while the map stays recognisable. The constrained SMACOF optimization is
provided by the sibling `spatialdeform` library; the backend retains landmark
sampling and linear-time placement so the 19k-node network remains tractable.
The backend installs `spatialdeform[rust]`, using its parallel native
majorization kernel when a compatible wheel is available and falling back to
NumPy/SciPy otherwise.
An optional TfL rail overlay adds Tube, Overground, DLR, and Elizabeth line
stations and segments with scheduled delay and current status-derived segment
impact.

## Layout

```
backend/
├── data/
│   ├── raw/         # fetched TfL data (gitignored), bootstrap inputs
│   ├── interim/     # bus-network.json, hourly-edge-times.json, anchors, matrices
│   └── processed/   # <city>-bus-layouts.json, <city>-bus-cartogram.json
├── scripts/         # numbered pipeline steps + run_pipeline.py
├── src/cartogram/   # importable library (the actual logic)
└── tests/
```

## Pipeline

| Step | Script | Output |
| --- | --- | --- |
| 01 | `01_fetch_tfl_static_data.py` | `data/raw/<city>-bus-raw/<city>-bus.geojson` (live TfL, optional) |
| 02 | `02_build_bus_network.py` | `data/interim/bus-network.json` |
| 03 | `03_generate_hourly_edge_times.py` | `data/interim/hourly-edge-times.json` |
| 04 | `04_sample_anchor_stops.py` | `data/interim/bus-network-anchors.json` |
| 05 | `05_compute_travel_time_matrices.py` | `data/interim/travel-time-matrices.npz` |
| 06 | `06_compute_geo_regularised_mds.py` | `data/processed/<city>-bus-layouts.json` |
| 07 | `07_export_frontend_json.py` | `frontend/public/data/<city>-bus-cartogram.json` |
| 08 | `08_plot_station_delay_by_hour.py` | `data/processed/station-delay-by-hour.{csv,svg}` |
| 09 | `09_plot_overall_delay_trend.py` | `data/processed/overall-delay-trend.{csv,png}` |
| 10 | `10_generate_delay_state_dataset.py` | `data/processed/<city>-delay-states.json` |
| 11 | `11_fetch_tfl_rail_network.py` | `data/interim/train-network.json`, `train-segment-delays.json` |
| 12 | `12_validate_multimodal_e2e.py` | validates rail source → frontend JSON completeness |

## Run

```bash
cd backend
uv sync
uv run python scripts/run_pipeline.py --city london      # MVP, synthetic hourly times
uv run python scripts/run_pipeline.py --city london --with-fetch   # include live TfL
uv run python scripts/run_pipeline.py --city london --with-rail    # include live TfL rail
```

Or run steps individually (`uv run python scripts/02_build_bus_network.py`, …).

To analyse stop-level delay and create a line chart:

```bash
cd backend
uv run python scripts/08_plot_station_delay_by_hour.py --top 10 --rank-by mean
uv run python scripts/09_plot_overall_delay_trend.py
uv run python scripts/10_generate_delay_state_dataset.py
uv run python scripts/07_export_frontend_json.py
```

### MVP notes

- No live API needed: step 02 falls back to the bootstrap street network and
  step 03 synthesises a diurnal congestion profile (`cartogram.config.DIURNAL`).
- Tunables live in `src/cartogram/config.py` (`LAM_GEO`, `LAM_SMOOTH`,
  `ANCHOR_BOOST`, `DIURNAL`, …) and as CLI flags on step 06.

### Rail delay provenance

Rail topology comes from TfL line route sequences and scheduled segment times
come from TfL timetables. `scheduled_delay_seconds` is the difference between a
time bucket's scheduled time and that segment's fastest scheduled time. Current
segment status is mapped from TfL line-status text to mentioned station spans.
Its `estimated_delay_seconds` is a severity-based estimate, not an observed
running-time measurement; closures and suspensions instead set `available=false`.

## The MDS objective (step 06)

\[
\mathcal{L}(X)=\sum_{i<j} w_{ij}(\lVert X_i-X_j\rVert - sT_{ij})^2
+\sum_i \lambda^{geo}_i\lVert X_i-G_i\rVert^2
+\lambda_{smooth}\sum_i\lVert X_i-X^{(h-1)}_i\rVert^2
\]

solved with `spatialdeform.spatial_smacof`. `lambda^geo_i` scales with each
stop's importance; `anchor` stops are pinned hard. See
`src/cartogram/mds.py`.
