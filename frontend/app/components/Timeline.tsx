"use client";

import { useEffect, useRef } from "react";
import { useClock } from "@/lib/clock";
import { useInteractionMode } from "@/lib/interactionMode";

interface Props {
  bucketCount: number;
}

export default function Timeline({ bucketCount }: Props) {
  const { playing, toggle } = useClock();
  const { bucketProgress } = useInteractionMode();
  const fillRef = useRef<HTMLDivElement | null>(null);
  const knobRef = useRef<HTMLDivElement | null>(null);

  const progressPct = Math.min(100, Math.max(0, bucketProgress * 100));

  useEffect(() => {
    if (fillRef.current) fillRef.current.style.width = `${progressPct}%`;
    if (knobRef.current) knobRef.current.style.left = `${progressPct}%`;
  }, [progressPct]);

  return (
    <div className="flex w-full items-center gap-4">
      <button
        type="button"
        onClick={toggle}
        aria-label={playing ? "Pause" : "Play"}
        className="flex h-10 w-10 shrink-0 items-center justify-center rounded-full border border-white/20 text-white transition-colors hover:border-white/60 hover:bg-white/5"
      >
        {playing ? (
          <svg width="14" height="14" viewBox="0 0 14 14" fill="currentColor">
            <rect x="2" y="1" width="3.5" height="12" rx="1" />
            <rect x="8.5" y="1" width="3.5" height="12" rx="1" />
          </svg>
        ) : (
          <svg width="14" height="14" viewBox="0 0 14 14" fill="currentColor">
            <path d="M3 1.5v11l9-5.5z" />
          </svg>
        )}
      </button>

      <div className="flex flex-1 flex-col gap-2">
        <div className="flex items-center justify-between font-mono text-[10px] uppercase tracking-[0.18em] text-white/45">
          <span>Bucket loop</span>
          <span>{bucketCount} states</span>
        </div>
        <div className="relative h-1.5 w-full rounded-full bg-white/10">
          <div
            ref={fillRef}
            className="absolute inset-y-0 left-0 rounded-full bg-white/70"
            style={{ width: `${progressPct}%` }}
          />
          <div
            ref={knobRef}
            className="absolute top-1/2 h-3.5 w-3.5 -translate-x-1/2 -translate-y-1/2 rounded-full bg-white shadow-[0_0_10px_rgba(255,255,255,0.6)]"
            style={{ left: `${progressPct}%` }}
          />
          {Array.from({ length: Math.max(0, bucketCount - 1) }).map((_, i) => (
            <div
              key={i}
              className="absolute top-0 h-full w-px bg-white/15"
              style={{ left: `${((i + 1) / bucketCount) * 100}%` }}
            />
          ))}
        </div>
      </div>
    </div>
  );
}
