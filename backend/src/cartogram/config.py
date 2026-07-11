"""Central paths and tunables for the cartogram pipeline."""

from __future__ import annotations

from pathlib import Path

# backend/ root (this file: backend/src/cartogram/config.py)
ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
RAW = DATA / "raw"
INTERIM = DATA / "interim"
PROCESSED = DATA / "processed"

# Frontend consumes one static JSON file from here.
FRONTEND_DATA = ROOT.parent / "frontend" / "public" / "data"

DEFAULT_CITY = "london"

# Bootstrap topology used when no fetched TfL data is present, so the pipeline
# is runnable out of the box. Points at the existing street-network GeoJSON.
BOOTSTRAP_GEOJSON = FRONTEND_DATA / "london.geojson"

# --- Travel-time model -----------------------------------------------------
V_FALLBACK = 8.0  # m/s, fallback bus speed when an edge has no time anywhere

# Representative hours of day to animate (the "pulse"). Timetable run times are
# bucketed to the nearest of these, with commute candidate hours included.
TIMEFRAME_HOURS = [5, 8, 11, 14, 17, 18, 21, 23]

# Schedule day-type preference when reading TfL timetables.
SCHEDULE_PREFERENCE = [
    "Monday to Thursday",
    "Monday to Friday",
    "Friday",
    "Saturday",
    "Sunday",
]

# Synthetic fallback diurnal multipliers (x free-flow) if no timetable is found.
DIURNAL: dict[str, tuple[str, float]] = {
    "05": ("05:00", 1.00),
    "08": ("08:00", 2.10),
    "11": ("11:00", 1.45),
    "14": ("14:00", 1.50),
    "17": ("17:00", 1.90),
    "18": ("18:00", 2.30),
    "21": ("21:00", 1.30),
    "23": ("23:00", 1.05),
}

# Timetable-derived run times are often too flat for a visible cartogram pulse:
# many edges report their minimum scheduled time in most buckets. These settings
# preserve per-edge timetable variation but increase visual contrast and blend in
# a global day profile so peak periods visibly expand.
TRAVEL_TIME_CONTRAST = 6.0
TRAVEL_TIME_DIURNAL_BLEND = 0.0
MAX_TRAVEL_TIME_RATIO = 5.0

# --- MDS solver ------------------------------------------------------------
LAM_GEO = 0.0007  # lower anchor weight gives travel-time stress more influence
LAM_SMOOTH = 0.0009  # retain continuity while allowing a stronger daily pulse
ANCHOR_BOOST = 25.0  # extra geo weight for anchor=true stops
MDS_ITERS = 3000  # dense SMACOF iterations for the landmark embedding
NODE_ITERS = 60  # per-node placement iterations against landmarks
N_LANDMARKS = 1000  # pivot stops for landmark MDS (dense solve; all stops is too large)
N_ANCHORS = 0  # subset of landmarks pinned hard to geography

# --- OSM street projection -------------------------------------------------
PROJECT_BUS_TO_OSM = True
OSM_NETWORK_TYPE = "drive"
OSM_PLACE_QUERY = "Greater London, England, United Kingdom"
OSM_BBOX_PAD_DEG = 0.02
OSM_MAX_SNAP_M = 350.0
OSM_ROUTE_MAX_FACTOR = 8.0
OSM_ROUTE_MAX_EXTRA_M = 600.0

# Optional render-only edge culls. Baseline-relative frontend warping preserves
# OSM route geometry, so these are disabled by default.
MAX_RENDER_EDGE_LAYOUT_DIST = 0.0
MAX_RENDER_EDGE_WARPED_LAYOUT_DIST = 0.0
KEEP_LARGEST_RENDER_COMPONENT = True

# --- Filenames -------------------------------------------------------------
BUS_NETWORK = "bus-network.json"
HOURLY_EDGE_TIMES = "hourly-edge-times.json"
ANCHORS = "bus-network-anchors.json"
MATRICES = "travel-time-matrices.npz"
OSM_GRAPHML = "london-osm-drive.graphml"
TRAIN_NETWORK = "train-network.json"
TRAIN_SEGMENT_DELAYS = "train-segment-delays.json"


def city_layouts(city: str) -> str:
    return f"{city}-bus-layouts.json"


def city_cartogram(city: str) -> str:
    return f"{city}-bus-cartogram.json"


def city_debug(city: str) -> str:
    return f"{city}-bus-debug.json"
