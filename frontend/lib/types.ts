/**
 * Frontend-first bus cartogram produced by the backend pipeline. Node positions
 * are precomputed per timeframe so visual distance ~ travel time.
 */
export type DelayBucket = "low" | "peak" | "daytime" | "easing";
export type NetworkMode = "bus" | "tube" | "overground" | "dlr" | "elizabeth-line" | "rail";

export interface SegmentStatusJSON {
  severity: number;
  description: string;
  reason?: string | null;
  available: boolean;
  estimated_delay_seconds?: number | null;
  affected_lines?: string[];
  estimate?: boolean;
}

/** Snake_case values used by the temporal bucket Select control. */
export type TemporalBucketValue = string;

export interface TemporalBucketJSON {
  bucket_id: DelayBucket;
  display_label: string;
  timestamp_range: string;
  representative_timeframe_id: string;
  raw_average_delay: number;
  visual_intensity: number;
  animation_order: number;
}

export interface TemporalBucket extends TemporalBucketJSON {
  /** Index into layout.steps for the representative hour snapshot. */
  stepIndex: number;
  /** Select control value (snake_case). */
  value: TemporalBucketValue;
}

export interface MDSLayoutJSON {
  version?: string;
  city: string;
  visual_baseline?: {
    timeframe_id: string;
  };
  temporal_buckets?: TemporalBucketJSON[];
  timeframes: {
    id: string;
    label: string;
    timestamp?: string;
    raw_average_delay?: number;
    delay_bucket?: DelayBucket;
    bucket_id?: DelayBucket;
    display_label?: string;
    timestamp_range?: string;
    animation_order?: number;
    visual_intensity?: number;
  }[];
  street_map?: {
    crs?: string;
    edges: {
      id: string;
      geometry: [number, number][];
      highway?: string;
    }[];
  };
  nodes: {
    id: string;
    name?: string | null;
    lat: number;
    lon: number;
    anchor?: boolean;
    type?: "bus_stop" | "rail_station";
    mode?: NetworkMode;
    modes?: NetworkMode[];
    routes?: string[];
    /** timeframe id -> [x, y] normalized 0..1 (y already flipped). */
    layouts: Record<string, [number, number]>;
  }[];
  edges: {
    id: string;
    source: string;
    target: string;
    routes?: string[];
    mode?: NetworkMode;
    modes?: NetworkMode[];
    /** Geographic polyline [[lon, lat], ...]. */
    geometry: [number, number][];
    /** timeframe id -> congestion 0..1. */
    congestion: Record<string, number>;
    travel_times?: Record<string, number>;
    scheduled_delay_seconds?: Record<string, number>;
    current_status?: SegmentStatusJSON | null;
  }[];
  network_summary?: {
    bus_nodes: number;
    rail_nodes: number;
    bus_edges: number;
    rail_edges: number;
    rail_lines: number;
  };
}

/** Render-ready layout: positions/congestion flattened into typed arrays. */
export interface MDSLayout {
  buckets: TemporalBucket[];
  steps: {
    t: string;
    timestamp: string;
    label: string;
    delayBucket: DelayBucket;
    rawAverageDelay: number;
    visualIntensity: number;
    bucketId: DelayBucket;
    displayLabel: string;
    timestampRange: string;
    animationOrder: number;
  }[];
  /** Node count. */
  n: number;
  /** Edge endpoint indices, length 2*E (a0,b0,a1,b1,...). */
  edges: Int32Array;
  /** Geographic node positions, normalized into the same 0..1 frame as geom. */
  geoNodes: Float32Array;
  /** Per-edge routed OSM polyline with progress along its endpoint chord. */
  geom: { x: number; y: number; t: number }[][];
  /** OSMnx street-reference polylines, normalized in the same frame. */
  streetGeom: { x: number; y: number }[][];
  /** Per step, smooth node-derived offsets aligned with flattened streetGeom points. */
  streetWarpOffsets: Float32Array[];
  /** Per step, node positions as Float32Array of length 2*n. */
  layouts: Float32Array[];
  /** Index of the geographic visual baseline in layouts/steps. */
  baselineStepIndex: number;
  /** Smoothed baseline-relative node offsets for each step. */
  warpOffsets: Float32Array[];
  /** Per step, per-edge congestion as Float32Array of length E. */
  congestion: Float32Array[];
  /** Bus stop labels aligned with node indices. */
  nodeNames: string[];
  /** TfL stop ids aligned with node indices. */
  nodeIds: string[];
  /** Route numbers per edge, aligned with geom/congestion indices. */
  edgeRoutes: string[][];
  /** Transport mode per edge. */
  edgeModes: NetworkMode[];
  /** Current TfL status-derived impact per edge. */
  edgeCurrentStatus: (SegmentStatusJSON | null)[];
  /** Per step, scheduled delay seconds per edge. */
  edgeDelaySeconds: Float32Array[];
  /** Routes serving each stop (for hover tooltips). */
  nodeRoutes: string[][];
  /** Primary transport mode per node. */
  nodeModes: NetworkMode[];
  networkSummary?: MDSLayoutJSON["network_summary"];
}
