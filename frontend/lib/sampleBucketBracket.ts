import type { TemporalBucket } from "./types";

export interface BucketBracket {
  i: number;
  j: number;
  frac: number;
  label: string;
  time: string;
  bucketIndex: number;
}

/**
 * Map clock progress [0, 1) to a bracket between consecutive temporal buckets.
 * Each bucket occupies an equal segment of the loop.
 */
export function sampleBucketBracket(buckets: TemporalBucket[], p: number): BucketBracket {
  const n = buckets.length;
  if (n === 0) {
    return { i: 0, j: 0, frac: 0, label: "", time: "", bucketIndex: 0 };
  }
  if (n === 1) {
    const b = buckets[0];
    return {
      i: b.stepIndex,
      j: b.stepIndex,
      frac: 0,
      label: b.display_label,
      time: b.timestamp_range,
      bucketIndex: 0,
    };
  }

  const wrapped = ((p % 1) + 1) % 1;
  const scaled = wrapped * n;
  const bucketIndex = Math.min(n - 1, Math.floor(scaled));
  const nextIndex = (bucketIndex + 1) % n;
  const frac = scaled - bucketIndex;

  const current = buckets[bucketIndex];
  const next = buckets[nextIndex];
  const display = frac < 0.5 ? current : next;

  return {
    i: current.stepIndex,
    j: next.stepIndex,
    frac,
    label: display.display_label,
    time: display.timestamp_range,
    bucketIndex: frac < 0.5 ? bucketIndex : nextIndex,
  };
}

export function bucketHoldBracket(bucket: TemporalBucket, bucketIndex: number): BucketBracket {
  return {
    i: bucket.stepIndex,
    j: bucket.stepIndex,
    frac: 0,
    label: bucket.display_label,
    time: bucket.timestamp_range,
    bucketIndex,
  };
}

export function bucketTransitionBracket(
  from: BucketBracket,
  to: TemporalBucket,
  toIndex: number,
  progress: number,
): BucketBracket {
  const frac = Math.max(0, Math.min(1, progress));
  const display = frac < 0.5 ? from : bucketHoldBracket(to, toIndex);
  return {
    i: from.i,
    j: to.stepIndex,
    frac,
    label: display.label,
    time: display.time,
    bucketIndex: frac < 0.5 ? from.bucketIndex : toIndex,
  };
}
