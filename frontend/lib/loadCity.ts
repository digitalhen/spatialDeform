import type { MDSLayout, MDSLayoutJSON } from "./types";

const BUS_CARTOGRAM = "/data/london-bus-cartogram.json";

/**
 * Load the precomputed London bus cartogram. Node positions are baked per
 * timeframe so visual distance ~ travel time; the frontend interpolates between
 * timeframes and streams typed arrays straight to the GPU.
 */
export async function loadBusCartogram(): Promise<MDSLayout> {
  const res = await fetch(BUS_CARTOGRAM);
  if (!res.ok) throw new Error(`Failed to load ${BUS_CARTOGRAM}`);
  const j = (await res.json()) as MDSLayoutJSON;

  const N = j.nodes.length;
  const tfIds = j.timeframes.map((tf) => tf.id);
  const steps = j.timeframes.map((tf) => ({
    t: tf.timestamp ?? tf.label,
    timestamp: tf.timestamp ?? tf.label,
    label: delayBucketLabel(tf.delay_bucket ?? "daytime"),
    delayBucket: tf.delay_bucket ?? "daytime",
    rawAverageDelay: tf.raw_average_delay ?? 0,
    visualIntensity: tf.visual_intensity ?? 0.5,
  }));

  const indexById = new Map<string, number>();
  j.nodes.forEach((nd, i) => indexById.set(nd.id, i));

  const layouts = tfIds.map((tf) => {
    const arr = new Float32Array(N * 2);
    j.nodes.forEach((nd, i) => {
      const p = nd.layouts[tf];
      if (p) {
        arr[i * 2] = p[0];
        arr[i * 2 + 1] = p[1];
      }
    });
    return arr;
  });

  const valid = j.edges.filter(
    (e) => indexById.has(e.source) && indexById.has(e.target),
  );
  const E = valid.length;
  const edges = new Int32Array(E * 2);
  valid.forEach((e, i) => {
    edges[i * 2] = indexById.get(e.source)!;
    edges[i * 2 + 1] = indexById.get(e.target)!;
  });

  let latSum = 0;
  for (const nd of j.nodes) latSum += nd.lat;
  const cosLat = Math.cos(((latSum / Math.max(1, N)) * Math.PI) / 180) || 1;

  const rawNodeX = new Float64Array(N);
  const rawNodeY = new Float64Array(N);
  let minX = Infinity;
  let minY = Infinity;
  let maxX = -Infinity;
  let maxY = -Infinity;
  const includeBounds = (x: number, y: number) => {
    if (x < minX) minX = x;
    if (y < minY) minY = y;
    if (x > maxX) maxX = x;
    if (y > maxY) maxY = y;
  };
  j.nodes.forEach((nd, i) => {
    const x = nd.lon * cosLat;
    const y = -nd.lat;
    rawNodeX[i] = x;
    rawNodeY[i] = y;
    includeBounds(x, y);
  });
  for (const e of valid) {
    for (const [lon, lat] of e.geometry) includeBounds(lon * cosLat, -lat);
  }
  for (const e of j.street_map?.edges ?? []) {
    for (const [lon, lat] of e.geometry) includeBounds(lon * cosLat, -lat);
  }
  const span = Math.max(maxX - minX, maxY - minY) || 1;
  const normX = (x: number) => (x - minX) / span;
  const normY = (y: number) => (y - minY) / span;

  const geoNodes = new Float32Array(N * 2);
  for (let i = 0; i < N; i++) {
    geoNodes[i * 2] = normX(rawNodeX[i]);
    geoNodes[i * 2 + 1] = normY(rawNodeY[i]);
  }

  const geom = valid.map((e) => {
    const a = indexById.get(e.source)!;
    const b = indexById.get(e.target)!;
    const ax = geoNodes[a * 2];
    const ay = geoNodes[a * 2 + 1];
    const bx = geoNodes[b * 2];
    const by = geoNodes[b * 2 + 1];
    const ux = bx - ax;
    const uy = by - ay;
    const denom = ux * ux + uy * uy || 1;
    return e.geometry.map(([lon, lat]) => {
      const x = normX(lon * cosLat);
      const y = normY(-lat);
      const t = Math.max(0, Math.min(1, ((x - ax) * ux + (y - ay) * uy) / denom));
      return { x, y, t };
    });
  });

  const streetGeom = (j.street_map?.edges ?? [])
    .map((e) =>
      e.geometry.map(([lon, lat]) => ({
        x: normX(lon * cosLat),
        y: normY(-lat),
      })),
    )
    .filter((pts) => pts.length >= 2);

  const congestion = tfIds.map((tf) => {
    const arr = new Float32Array(E);
    valid.forEach((e, i) => {
      arr[i] = e.congestion[tf] ?? 0;
    });
    return arr;
  });

  const nodeNames = j.nodes.map((nd) => nd.name?.trim() || nd.id);
  const nodeIds = j.nodes.map((nd) => nd.id);
  const edgeRoutes = valid.map((e) => e.routes ?? []);

  const nodeRoutes: string[][] = Array.from({ length: N }, () => []);
  valid.forEach((e) => {
    const a = indexById.get(e.source)!;
    const b = indexById.get(e.target)!;
    const routes = e.routes ?? [];
    for (const r of routes) {
      if (!nodeRoutes[a].includes(r)) nodeRoutes[a].push(r);
      if (!nodeRoutes[b].includes(r)) nodeRoutes[b].push(r);
    }
  });
  nodeRoutes.forEach((routes) => routes.sort((a, b) => a.localeCompare(b, undefined, { numeric: true })));

  return {
    steps,
    n: N,
    edges,
    geoNodes,
    geom,
    streetGeom,
    layouts,
    congestion,
    nodeNames,
    nodeIds,
    edgeRoutes,
    nodeRoutes,
  };
}

function delayBucketLabel(bucket: "low" | "peak" | "daytime" | "easing"): string {
  switch (bucket) {
    case "low":
      return "LOW-DELAY BASELINE";
    case "peak":
      return "PEAK DELAY";
    case "daytime":
      return "STABLE DAYTIME DELAY";
    case "easing":
      return "EASING LATE-EVENING DELAY";
  }
}
