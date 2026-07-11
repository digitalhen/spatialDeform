"use client";

import Select from "@/components/ui/select";
import type { TemporalBucket, TemporalBucketValue } from "@/lib/types";

const BUCKET_ICONS: Record<string, string> = {
  low: "🌘",
  peak: "🔥",
  daytime: "☀️",
  easing: "🌙",
};

interface Props {
  buckets: TemporalBucket[];
  value: TemporalBucketValue;
  onChange: (value: TemporalBucketValue) => void;
}

export function TemporalBucketSelect({ buckets, value, onChange }: Props) {
  const data = buckets.map((bucket) => ({
    id: bucket.value,
    label: bucket.display_label,
    value: bucket.value,
    description: bucket.timestamp_range,
    icon: BUCKET_ICONS[bucket.bucket_id] ?? "⏱",
    custom: (
      <label htmlFor={`${bucket.value}-radio`}>
        <input
          type="radio"
          name="temporal-bucket"
          id={`${bucket.value}-radio`}
          checked={bucket.value === value}
          readOnly
        />
      </label>
    ),
  }));

  return <Select data={data} value={value} onChange={(v) => onChange(v as TemporalBucketValue)} />;
}
