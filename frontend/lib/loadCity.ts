import type {
  DelayBucket,
  MDSLayout,
  MDSLayoutJSON,
  TemporalBucket,
  TemporalBucketJSON,
  TemporalBucketValue,
} from "./types";

const BUS_CARTOGRAM = "/data/london-bus-cartogram.json";

const FALLBACK_BUCKETS: TemporalBucketJSON[] = [
  {
    bucket_id: "low",
    display_label: "LOW-DELAY BASELINE",
    timestamp_range: "05:00",
    representative_timeframe_id: "05",
    raw_average_delay: 0,
    visual_intensity: 0,
    animation_order: 0,
  },
  {
    bucket_id: "peak",
    display_label: "PEAK DELAY",
    timestamp_range: "08:00",
    representative_timeframe_id: "08",
    raw_average_delay: 0,
    visual_intensity: 1,
    animation_order: 1,
  },
  {
    bucket_id: "daytime",
    display_label: "STABLE DAYTIME DELAY",
    timestamp_range: "11:00–21:00",
    representative_timeframe_id: "14",
    raw_average_delay: 0,
    visual_intensity: 0.62,
    animation_order: 2,
  },
  {
    bucket_id: "easing",
    display_label: "EASING LATE-EVENING DELAY",
    timestamp_range: "23:00",
    representative_timeframe_id: "23",
    raw_average_delay: 0,
    visual_intensity: 0.36,
    animation_order: 3,
  },
];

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
  const tfIndexById = new Map(tfIds.map((id, i) => [id, i]));
  const steps = j.timeframes.map((tf) => {
    const bucketId = tf.bucket_id ?? tf.delay_bucket ?? "daytime";
    return {
      t: tf.timestamp ?? tf.label,
      timestamp: tf.timestamp ?? tf.label,
      label: tf.display_label ?? delayBucketLabel(bucketId),
      delayBucket: bucketId,
      rawAverageDelay: tf.raw_average_delay ?? 0,
      visualIntensity: tf.visual_intensity ?? 0.5,
      bucketId,
      displayLabel: tf.display_label ?? delayBucketLabel(bucketId),
      timestampRange: tf.timestamp_range ?? tf.timestamp ?? tf.label,
      animationOrder: tf.animation_order ?? bucketAnimationOrder(bucketId),
    };
  });

  const bucketSource = j.temporal_buckets?.length ? j.temporal_buckets : FALLBACK_BUCKETS;
  const buckets = buildBuckets(bucketSource, tfIndexById);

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
    buckets,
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

function buildBuckets(
  source: TemporalBucketJSON[],
  tfIndexById: Map<string, number>,
): TemporalBucket[] {
  return [...source]
    .sort((a, b) => a.animation_order - b.animation_order)
    .map((bucket) => {
      const repId = bucket.representative_timeframe_id;
      const stepIndex = tfIndexById.get(repId) ?? tfIndexById.get(repId.padStart(2, "0")) ?? 0;
      return {
        ...bucket,
        stepIndex,
        value: bucketValue(bucket.bucket_id),
      };
    });
}

export function bucketValue(bucketId: DelayBucket): TemporalBucketValue {
  switch (bucketId) {
    case "low":
      return "low_delay_baseline";
    case "peak":
      return "peak_delay";
    case "daytime":
      return "stable_daytime_delay";
    case "easing":
      return "easing_late_evening_delay";
  }
}

export function bucketIdFromValue(value: TemporalBucketValue): DelayBucket {
  switch (value) {
    case "low_delay_baseline":
      return "low";
    case "peak_delay":
      return "peak";
    case "stable_daytime_delay":
      return "daytime";
    case "easing_late_evening_delay":
      return "easing";
  }
}

function bucketAnimationOrder(bucket: DelayBucket): number {
  switch (bucket) {
    case "low":
      return 0;
    case "peak":
      return 1;
    case "daytime":
      return 2;
    case "easing":
      return 3;
  }
}

function delayBucketLabel(bucket: DelayBucket): string {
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
