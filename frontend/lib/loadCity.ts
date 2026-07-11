import type {
  DelayBucket,
  MDSLayout,
  MDSLayoutJSON,
  NetworkMode,
  TemporalBucket,
  TemporalBucketJSON,
  TemporalBucketValue,
} from "./types";

const BUS_CARTOGRAM = "/data/london-bus-cartogram.json";
const MAX_NODE_WARP = 0.075;
const WARP_SMOOTHING_ITERATIONS = 6;
const WARP_SMOOTHING_ALPHA = 0.65;
const STREET_WARP_GRID_SIZE = 72;
const STREET_WARP_BLUR_PASSES = 4;
const RENDER_GEOMETRY_TOLERANCE = 0.00005;

const FALLBACK_BUCKETS: TemporalBucketJSON[] = [
  {
    bucket_id: "daytime",
    display_label: "14:00 BASELINE",
    timestamp_range: "14:00",
    representative_timeframe_id: "14",
    raw_average_delay: 0,
    visual_intensity: 0,
    animation_order: 0,
  },
  {
    bucket_id: "low",
    display_label: "EARLY LOW-DELAY CONTRAST",
    timestamp_range: "05:00",
    representative_timeframe_id: "05",
    raw_average_delay: 0,
    visual_intensity: 1,
    animation_order: 1,
  },
  {
    bucket_id: "peak",
    display_label: "MORNING PEAK DELAY",
    timestamp_range: "08:00",
    representative_timeframe_id: "08",
    raw_average_delay: 0,
    visual_intensity: 0.8,
    animation_order: 2,
  },
  {
    bucket_id: "easing",
    display_label: "LATE-EVENING CONTRAST",
    timestamp_range: "23:00",
    representative_timeframe_id: "23",
    raw_average_delay: 0,
    visual_intensity: 0.52,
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
  const baselineStepIndex =
    tfIndexById.get(j.visual_baseline?.timeframe_id ?? "14") ??
    steps.findIndex((step) => step.visualIntensity === 0);
  const warpOffsets = buildSmoothedWarpOffsets(
    layouts,
    Math.max(0, baselineStepIndex),
    edges,
    N,
  );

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
    const points = e.geometry.map(([lon, lat]) => {
      const x = normX(lon * cosLat);
      const y = normY(-lat);
      const t = Math.max(0, Math.min(1, ((x - ax) * ux + (y - ay) * uy) / denom));
      return { x, y, t };
    });
    return simplifyPolyline(points, RENDER_GEOMETRY_TOLERANCE);
  });

  const streetGeom = (j.street_map?.edges ?? [])
    .map((e) =>
      simplifyPolyline(e.geometry.map(([lon, lat]) => ({
        x: normX(lon * cosLat),
        y: normY(-lat),
      })), RENDER_GEOMETRY_TOLERANCE),
    )
    .filter((pts) => pts.length >= 2);
  const streetWarpOffsets = buildStreetWarpOffsets(
    streetGeom,
    geoNodes,
    warpOffsets,
  );

  const congestion = tfIds.map((tf) => {
    const arr = new Float32Array(E);
    valid.forEach((e, i) => {
      arr[i] = e.congestion[tf] ?? 0;
    });
    return arr;
  });
  const edgeDelaySeconds = tfIds.map((tf) => {
    const arr = new Float32Array(E);
    valid.forEach((e, i) => {
      arr[i] = e.scheduled_delay_seconds?.[tf] ?? 0;
    });
    return arr;
  });

  const nodeNames = j.nodes.map((nd) => nd.name?.trim() || nd.id);
  const nodeIds = j.nodes.map((nd) => nd.id);
  const edgeRoutes = valid.map((e) => e.routes ?? []);
  const edgeModes = valid.map((e) => (e.mode ?? "bus") as NetworkMode);
  const edgeCurrentStatus = valid.map((e) => e.current_status ?? null);
  const nodeModes = j.nodes.map((nd) => (nd.mode ?? "bus") as NetworkMode);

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
    streetWarpOffsets,
    layouts,
    baselineStepIndex: Math.max(0, baselineStepIndex),
    warpOffsets,
    congestion,
    nodeNames,
    nodeIds,
    edgeRoutes,
    edgeModes,
    edgeCurrentStatus,
    edgeDelaySeconds,
    nodeRoutes,
    nodeModes,
    networkSummary: j.network_summary,
  };
}

function simplifyPolyline<T extends { x: number; y: number }>(
  points: T[],
  tolerance: number,
): T[] {
  if (points.length <= 2) return points;

  const keep = new Uint8Array(points.length);
  keep[0] = 1;
  keep[points.length - 1] = 1;
  const stack: [number, number][] = [[0, points.length - 1]];
  const toleranceSquared = tolerance * tolerance;

  while (stack.length > 0) {
    const [start, end] = stack.pop()!;
    const a = points[start];
    const b = points[end];
    const dx = b.x - a.x;
    const dy = b.y - a.y;
    const lengthSquared = dx * dx + dy * dy;
    let bestIndex = -1;
    let bestDistanceSquared = toleranceSquared;

    for (let i = start + 1; i < end; i++) {
      const point = points[i];
      const projection = lengthSquared > 0
        ? Math.max(0, Math.min(1, ((point.x - a.x) * dx + (point.y - a.y) * dy) / lengthSquared))
        : 0;
      const nearestX = a.x + dx * projection;
      const nearestY = a.y + dy * projection;
      const px = point.x - nearestX;
      const py = point.y - nearestY;
      const distanceSquared = px * px + py * py;
      if (distanceSquared > bestDistanceSquared) {
        bestDistanceSquared = distanceSquared;
        bestIndex = i;
      }
    }

    if (bestIndex >= 0) {
      keep[bestIndex] = 1;
      stack.push([start, bestIndex], [bestIndex, end]);
    }
  }

  return points.filter((_, index) => keep[index] === 1);
}

function buildStreetWarpOffsets(
  streetGeom: { x: number; y: number }[][],
  geoNodes: Float32Array,
  warpOffsets: Float32Array[],
): Float32Array[] {
  const gridSize = STREET_WARP_GRID_SIZE;
  const cellCount = gridSize * gridSize;
  const nodeCount = geoNodes.length / 2;
  const streetPointCount = streetGeom.reduce((sum, points) => sum + points.length, 0);
  const nodeCells = new Int32Array(nodeCount);
  const cellCounts = new Uint32Array(cellCount);

  const cellFor = (x: number, y: number) => {
    const gx = Math.max(0, Math.min(gridSize - 1, Math.round(x * (gridSize - 1))));
    const gy = Math.max(0, Math.min(gridSize - 1, Math.round(y * (gridSize - 1))));
    return gy * gridSize + gx;
  };

  for (let i = 0; i < nodeCount; i++) {
    const cell = cellFor(geoNodes[i * 2], geoNodes[i * 2 + 1]);
    nodeCells[i] = cell;
    cellCounts[cell]++;
  }

  const sampleX0 = new Uint16Array(streetPointCount);
  const sampleY0 = new Uint16Array(streetPointCount);
  const sampleFx = new Float32Array(streetPointCount);
  const sampleFy = new Float32Array(streetPointCount);
  let pointIndex = 0;
  for (const points of streetGeom) {
    for (const point of points) {
      const gx = Math.max(0, Math.min(gridSize - 1, point.x * (gridSize - 1)));
      const gy = Math.max(0, Math.min(gridSize - 1, point.y * (gridSize - 1)));
      const x0 = Math.min(gridSize - 2, Math.floor(gx));
      const y0 = Math.min(gridSize - 2, Math.floor(gy));
      sampleX0[pointIndex] = x0;
      sampleY0[pointIndex] = y0;
      sampleFx[pointIndex] = gx - x0;
      sampleFy[pointIndex] = gy - y0;
      pointIndex++;
    }
  }

  return warpOffsets.map((nodeOffsets) => {
    const result = new Float32Array(streetPointCount * 2);
    if (!nodeOffsets.some((value) => value !== 0)) return result;

    let gridX = new Float32Array(cellCount);
    let gridY = new Float32Array(cellCount);
    for (let i = 0; i < nodeCount; i++) {
      const cell = nodeCells[i];
      gridX[cell] += nodeOffsets[i * 2];
      gridY[cell] += nodeOffsets[i * 2 + 1];
    }
    for (let cell = 0; cell < cellCount; cell++) {
      const count = cellCounts[cell];
      if (count > 0) {
        gridX[cell] /= count;
        gridY[cell] /= count;
      }
    }

    const visited = new Uint8Array(cellCount);
    const queue = new Int32Array(cellCount);
    let head = 0;
    let tail = 0;
    for (let cell = 0; cell < cellCount; cell++) {
      if (cellCounts[cell] > 0) {
        visited[cell] = 1;
        queue[tail++] = cell;
      }
    }
    while (head < tail) {
      const cell = queue[head++];
      const x = cell % gridSize;
      const y = Math.floor(cell / gridSize);
      const neighbors = [
        x > 0 ? cell - 1 : -1,
        x + 1 < gridSize ? cell + 1 : -1,
        y > 0 ? cell - gridSize : -1,
        y + 1 < gridSize ? cell + gridSize : -1,
      ];
      for (const neighbor of neighbors) {
        if (neighbor < 0 || visited[neighbor]) continue;
        visited[neighbor] = 1;
        gridX[neighbor] = gridX[cell];
        gridY[neighbor] = gridY[cell];
        queue[tail++] = neighbor;
      }
    }

    for (let pass = 0; pass < STREET_WARP_BLUR_PASSES; pass++) {
      const nextX = new Float32Array(cellCount);
      const nextY = new Float32Array(cellCount);
      for (let y = 0; y < gridSize; y++) {
        for (let x = 0; x < gridSize; x++) {
          const cell = y * gridSize + x;
          let sumX = gridX[cell] * 4;
          let sumY = gridY[cell] * 4;
          let weight = 4;
          if (x > 0) {
            sumX += gridX[cell - 1];
            sumY += gridY[cell - 1];
            weight++;
          }
          if (x + 1 < gridSize) {
            sumX += gridX[cell + 1];
            sumY += gridY[cell + 1];
            weight++;
          }
          if (y > 0) {
            sumX += gridX[cell - gridSize];
            sumY += gridY[cell - gridSize];
            weight++;
          }
          if (y + 1 < gridSize) {
            sumX += gridX[cell + gridSize];
            sumY += gridY[cell + gridSize];
            weight++;
          }
          nextX[cell] = sumX / weight;
          nextY[cell] = sumY / weight;
        }
      }
      gridX = nextX;
      gridY = nextY;
    }

    for (let i = 0; i < streetPointCount; i++) {
      const x0 = sampleX0[i];
      const y0 = sampleY0[i];
      const fx = sampleFx[i];
      const fy = sampleFy[i];
      const c00 = y0 * gridSize + x0;
      const c10 = c00 + 1;
      const c01 = c00 + gridSize;
      const c11 = c01 + 1;
      const topX = gridX[c00] + (gridX[c10] - gridX[c00]) * fx;
      const topY = gridY[c00] + (gridY[c10] - gridY[c00]) * fx;
      const bottomX = gridX[c01] + (gridX[c11] - gridX[c01]) * fx;
      const bottomY = gridY[c01] + (gridY[c11] - gridY[c01]) * fx;
      result[i * 2] = topX + (bottomX - topX) * fy;
      result[i * 2 + 1] = topY + (bottomY - topY) * fy;
    }
    return result;
  });
}

function buildSmoothedWarpOffsets(
  layouts: Float32Array[],
  baselineStepIndex: number,
  edges: Int32Array,
  nodeCount: number,
): Float32Array[] {
  const baseline = layouts[baselineStepIndex];
  if (!baseline) return layouts.map(() => new Float32Array(nodeCount * 2));

  const degree = new Int32Array(nodeCount);
  for (let i = 0; i < edges.length; i += 2) {
    degree[edges[i]]++;
    degree[edges[i + 1]]++;
  }

  return layouts.map((state, stateIndex) => {
    if (stateIndex === baselineStepIndex) return new Float32Array(nodeCount * 2);

    let current = new Float32Array(nodeCount * 2);
    for (let i = 0; i < current.length; i++) current[i] = state[i] - baseline[i];

    for (let iteration = 0; iteration < WARP_SMOOTHING_ITERATIONS; iteration++) {
      const sums = new Float32Array(nodeCount * 2);
      for (let i = 0; i < edges.length; i += 2) {
        const a = edges[i];
        const b = edges[i + 1];
        sums[a * 2] += current[b * 2];
        sums[a * 2 + 1] += current[b * 2 + 1];
        sums[b * 2] += current[a * 2];
        sums[b * 2 + 1] += current[a * 2 + 1];
      }
      const next = new Float32Array(nodeCount * 2);
      for (let i = 0; i < nodeCount; i++) {
        const k = i * 2;
        if (degree[i] === 0) {
          next[k] = current[k];
          next[k + 1] = current[k + 1];
          continue;
        }
        const averageX = sums[k] / degree[i];
        const averageY = sums[k + 1] / degree[i];
        next[k] = current[k] + (averageX - current[k]) * WARP_SMOOTHING_ALPHA;
        next[k + 1] = current[k + 1] + (averageY - current[k + 1]) * WARP_SMOOTHING_ALPHA;
      }
      current = next;
    }

    for (let i = 0; i < nodeCount; i++) {
      const k = i * 2;
      const magnitude = Math.hypot(current[k], current[k + 1]);
      if (magnitude > MAX_NODE_WARP) {
        const scale = MAX_NODE_WARP / magnitude;
        current[k] *= scale;
        current[k + 1] *= scale;
      }
    }
    return current;
  });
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
        value: bucketValue(bucket),
      };
    });
}

export function bucketValue(bucket: TemporalBucketJSON): TemporalBucketValue {
  return `${bucket.bucket_id}:${bucket.representative_timeframe_id}`;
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
