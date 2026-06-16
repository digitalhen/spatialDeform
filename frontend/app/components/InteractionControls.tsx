"use client";

import { TemporalBucketSelect } from "./TemporalBucketSelect";
import Timeline from "./Timeline";
import { useInteractionMode, type InteractionMode } from "@/lib/interactionMode";
import type { MDSLayout } from "@/lib/types";

interface Props {
  layout: MDSLayout;
}

export default function InteractionControls({ layout }: Props) {
  const { mode, setMode, selectedBucketValue, selectBucket } = useInteractionMode();

  return (
    <div className="flex w-full flex-col gap-4 sm:flex-row sm:items-end sm:gap-8">
      <div className="flex w-full flex-col gap-3">
        <ModeSwitch mode={mode} onChange={setMode} />
        {mode === "animate" ? (
          <Timeline bucketCount={layout.buckets.length} />
        ) : (
          <TemporalBucketSelect
            buckets={layout.buckets}
            value={selectedBucketValue}
            onChange={selectBucket}
          />
        )}
      </div>
    </div>
  );
}

function ModeSwitch({
  mode,
  onChange,
}: {
  mode: InteractionMode;
  onChange: (mode: InteractionMode) => void;
}) {
  return (
    <div className="inline-flex w-fit rounded-full border border-white/15 bg-black/40 p-1">
      <button
        type="button"
        onClick={() => onChange("animate")}
        className={`rounded-full px-4 py-1.5 text-[11px] font-medium uppercase tracking-[0.18em] transition-colors ${
          mode === "animate"
            ? "bg-white text-black"
            : "text-white/60 hover:text-white"
        }`}
      >
        Animate
      </button>
      <button
        type="button"
        onClick={() => onChange("compare")}
        className={`rounded-full px-4 py-1.5 text-[11px] font-medium uppercase tracking-[0.18em] transition-colors ${
          mode === "compare"
            ? "bg-white text-black"
            : "text-white/60 hover:text-white"
        }`}
      >
        Compare
      </button>
    </div>
  );
}
