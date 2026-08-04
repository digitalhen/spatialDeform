# Notebook data

## NYC Taxi Trip Duration (Section 3)

Competition: <https://www.kaggle.com/c/nyc-taxi-trip-duration>

`train.csv` should live in this folder. The notebook also auto-copies from:

- `~/Downloads/nyc-taxi-trip-duration/train.csv`
- `~/Downloads/train.csv`

Manual copy:

```bash
cp ~/Downloads/nyc-taxi-trip-duration/train.csv spatialdeform/notebooks/data/
```

Or download via the Kaggle API after accepting competition rules:

```bash
cd spatialdeform
uv run kaggle competitions download -c nyc-taxi-trip-duration -f train.zip -p notebooks/data
unzip -o notebooks/data/train.zip -d notebooks/data
```

`train.csv` is gitignored (~191 MB). Kaggle credentials, downloaded archives,
OSM caches, and generated notebook outputs must also remain outside Git.

After the file is available, start Jupyter from the package directory and run
the notebook cells in order:

```bash
uv run jupyter lab notebooks/test_spatialdeform.ipynb
```

The NYC analysis is intentionally illustrative. It assigns each trip's
straight-line average speed to the nearest edge at the trip midpoint; it is not
full route map-matching and should not be described as calibrated traffic data.
