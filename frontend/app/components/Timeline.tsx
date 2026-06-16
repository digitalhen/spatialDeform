"use client";

import { useEffect, useRef, useState } from "react";
import { useClock } from "@/lib/clock";

interface Props {
  time: string;
  label: string;
}

export default function Timeline({ time, label }: Props) {
  const { subscribe, playing, toggle, seek } = useClock();
  const trackRef = useRef<HTMLDivElement | null>(null);
  const fillRef = useRef<HTMLDivElement | null>(null);
  const knobRef = useRef<HTMLDivElement | null>(null);
  const [dragging, setDragging] = useState(false);

  useEffect(() => {
    return subscribe((p) => {
      if (fillRef.current) fillRef.current.style.width = `${p * 100}%`;
      if (knobRef.current) knobRef.current.style.left = `${p * 100}%`;
    });
  }, [subscribe]);

  useEffect(() => {
    if (!dragging) return;
    const onMove = (e: PointerEvent) => {
      const track = trackRef.current;
      if (!track) return;
      const rect = track.getBoundingClientRect();
      seek((e.clientX - rect.left) / rect.width);
    };
    const onUp = () => setDragging(false);
    window.addEventListener("pointermove", onMove);
    window.addEventListener("pointerup", onUp);
    return () => {
      window.removeEventListener("pointermove", onMove);
      window.removeEventListener("pointerup", onUp);
    };
  }, [dragging, seek]);

  const onPointerDown = (e: React.PointerEvent) => {
    const rect = trackRef.current?.getBoundingClientRect();
    if (rect) seek((e.clientX - rect.left) / rect.width);
    setDragging(true);
  };

  return (
    <div className="flex w-full items-center gap-4">
      <button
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
        <div className="flex items-baseline justify-between font-mono text-xs">
          <span className="text-white/90">{time}</span>
          <span className="uppercase tracking-[0.2em] text-white/45">{label}</span>
        </div>
        <div
          ref={trackRef}
          onPointerDown={onPointerDown}
          className="relative h-1.5 w-full cursor-pointer rounded-full bg-white/10"
        >
          <div
            ref={fillRef}
            className="absolute inset-y-0 left-0 rounded-full bg-white/70"
            style={{ width: "0%" }}
          />
          <div
            ref={knobRef}
            className="absolute top-1/2 h-3.5 w-3.5 -translate-x-1/2 -translate-y-1/2 rounded-full bg-white shadow-[0_0_10px_rgba(255,255,255,0.6)]"
            style={{ left: "0%" }}
          />
        </div>
      </div>
    </div>
  );
}
