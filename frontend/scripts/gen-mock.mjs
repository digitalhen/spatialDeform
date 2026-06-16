#!/usr/bin/env node
// Generates deterministic mock street-network GeoJSON for the four cities,
// matching the schema the real pipeline emits. Driving-time series are NOT
// generated here; drop real <city>.timeseries.json files into public/data.
// Output: frontend/public/data/<city>.geojson
//
// Run: node scripts/gen-mock.mjs

import { mkdir, writeFile } from "node:fs/promises";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const __dirname = dirname(fileURLToPath(import.meta.url));
const OUT_DIR = join(__dirname, "..", "public", "data");

// Approx city centers (lon, lat) just for plausible coordinates.
const CITIES = {
  london: { center: [-0.1278, 51.5074], cols: 11, rows: 10, seed: 11 },
  liverpool: { center: [-2.9916, 53.4084], cols: 10, rows: 9, seed: 23 },
  edinburgh: { center: [-3.1883, 55.9533], cols: 10, rows: 10, seed: 37 },
  manchester: { center: [-2.2426, 53.4808], cols: 11, rows: 9, seed: 53 },
};

function mulberry32(seed) {
  let a = seed >>> 0;
  return function () {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function buildNetwork(cfg) {
  const rng = mulberry32(cfg.seed);
  const { cols, rows, center } = cfg;
  // Geographic spread ~ a few km.
  const spanLon = 0.09;
  const spanLat = 0.06;
  const jitter = 0.32; // fraction of a cell

  const nodes = [];
  const grid = []; // grid[r][c] -> node index or null
  let idx = 0;
  for (let r = 0; r < rows; r++) {
    grid[r] = [];
    for (let c = 0; c < cols; c++) {
      // Drop a few nodes near the edges for organic shape.
      const edgeDrop = (r === 0 || c === 0 || r === rows - 1 || c === cols - 1) && rng() < 0.25;
      if (edgeDrop) {
        grid[r][c] = null;
        continue;
      }
      const fx = (c + (rng() - 0.5) * jitter) / (cols - 1);
      const fy = (r + (rng() - 0.5) * jitter) / (rows - 1);
      const lon = center[0] - spanLon / 2 + fx * spanLon;
      const lat = center[1] + spanLat / 2 - fy * spanLat;
      grid[r][c] = idx;
      nodes.push({
        id: `n${idx}`,
        lon: +lon.toFixed(6),
        lat: +lat.toFixed(6),
        // Normalized radial distance from center for congestion modeling.
        rc: Math.hypot((c / (cols - 1)) - 0.5, (r / (rows - 1)) - 0.5) / 0.7071,
      });
      idx++;
    }
  }

  const edges = [];
  const addEdge = (a, b) => {
    if (a == null || b == null) return;
    const na = nodes[a];
    const nb = nodes[b];
    edges.push({
      id: `${na.id}-${nb.id}`,
      u: na.id,
      v: nb.id,
      a,
      b,
      coords: [
        [na.lon, na.lat],
        [nb.lon, nb.lat],
      ],
      // Mean radial distance -> rush hour bites hardest near the center.
      rc: (na.rc + nb.rc) / 2,
      phase: rng() * Math.PI * 2,
    });
  };

  for (let r = 0; r < rows; r++) {
    for (let c = 0; c < cols; c++) {
      const here = grid[r][c];
      if (here == null) continue;
      if (c + 1 < cols && rng() > 0.12) addEdge(here, grid[r][c + 1]);
      if (r + 1 < rows && rng() > 0.12) addEdge(here, grid[r + 1][c]);
      // Occasional diagonal "arterial".
      if (r + 1 < rows && c + 1 < cols && rng() < 0.12) addEdge(here, grid[r + 1][c + 1]);
    }
  }

  return { nodes, edges };
}

function toGeoJSON(net) {
  const features = [];
  for (const n of net.nodes) {
    features.push({
      type: "Feature",
      geometry: { type: "Point", coordinates: [n.lon, n.lat] },
      properties: { feature_type: "node", osmid: n.id },
    });
  }
  for (const e of net.edges) {
    features.push({
      type: "Feature",
      geometry: { type: "LineString", coordinates: e.coords },
      properties: { feature_type: "edge", id: e.id, u: e.u, v: e.v },
    });
  }
  return { type: "FeatureCollection", features };
}

async function main() {
  await mkdir(OUT_DIR, { recursive: true });
  for (const [city, cfg] of Object.entries(CITIES)) {
    const net = buildNetwork(cfg);
    const geo = toGeoJSON(net);
    await writeFile(join(OUT_DIR, `${city}.geojson`), JSON.stringify(geo));
    console.log(`${city}: ${net.nodes.length} nodes, ${net.edges.length} edges`);
  }
  console.log(`\nWrote mock geojson to ${OUT_DIR}`);
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
