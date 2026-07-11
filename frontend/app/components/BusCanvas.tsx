"use client";

import { useInteractionMode } from "@/lib/interactionMode";
import { useMDSAnimation, type InspectHit } from "./useMDSAnimation";
import { useViewport } from "./useViewport";
import type { MDSLayout } from "@/lib/types";
import { useCallback, useRef, useState } from "react";

interface Props {
  layout: MDSLayout | null;
  onMoment?: (label: string, time: string) => void;
  className?: string;
}

export default function BusCanvas({ layout, onMoment, className }: Props) {
  const ref = useRef<HTMLCanvasElement | null>(null);
  const rerenderRef = useRef<(() => void) | null>(null);
  const inspectRef = useRef<((clientX: number, clientY: number) => InspectHit | null) | null>(null);
  const [inspect, setInspect] = useState<InspectHit | null>(null);
  const { subscribeBracket } = useInteractionMode();

  const onHover = useCallback((clientX: number, clientY: number) => {
    const hit = inspectRef.current?.(clientX, clientY) ?? null;
    setInspect(hit);
  }, []);

  const onLeave = useCallback(() => setInspect(null), []);

  const { viewportRef, reset } = useViewport(ref, {
    onChange: () => rerenderRef.current?.(),
    onHover,
    onLeave,
  });

  useMDSAnimation(ref, layout, {
    viewportRef,
    rerenderRef,
    inspectRef,
    subscribeBracket,
    onMoment,
  });

  return (
    <div className="relative h-full w-full">
      <canvas
        ref={ref}
        className={className ?? "block h-full w-full touch-none cursor-grab active:cursor-grabbing"}
      />
      {inspect && (
        <div
          className="pointer-events-none fixed z-50 max-w-xs rounded-md border border-white/15 bg-black/85 px-3 py-2 text-xs text-white shadow-lg backdrop-blur-sm"
          style={{ left: inspect.clientX + 14, top: inspect.clientY + 14 }}
        >
          <div className="font-medium text-white/95">{inspect.name}</div>
          {inspect.routes.length > 0 && (
            <div className="mt-1 text-[10px] leading-4 text-white/55">
              {inspect.kind === "stop" ? "Routes" : "Line"}: {inspect.routes.join(", ")}
            </div>
          )}
        </div>
      )}
      <div className="pointer-events-none absolute right-4 top-24 z-20 flex flex-col items-end gap-2 text-[10px] uppercase tracking-[0.2em] text-white/40 sm:right-5 sm:top-16">
        <span className="hidden sm:inline">Scroll to zoom · drag to pan</span>
        <button
          type="button"
          onClick={reset}
          className="pointer-events-auto rounded-full border border-white/20 px-3 py-1.5 text-[10px] tracking-[0.18em] text-white/70 transition-colors hover:border-white/50 hover:text-white"
        >
          Reset view
        </button>
      </div>
    </div>
  );
}
