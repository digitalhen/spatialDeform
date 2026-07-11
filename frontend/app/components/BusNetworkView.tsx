"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import BusCanvas from "./BusCanvas";
import InteractionControls from "./InteractionControls";
import Legend from "./Legend";
import { ClockProvider } from "@/lib/clock";
import { InteractionModeProvider } from "@/lib/interactionMode";
import { loadBusCartogram } from "@/lib/loadCity";
import type { MDSLayout } from "@/lib/types";

export default function BusNetworkView() {
  return (
    <ClockProvider>
      <BusNetworkShell />
    </ClockProvider>
  );
}

function BusNetworkShell() {
  const [layout, setLayout] = useState<MDSLayout | null>(null);
  const [error, setError] = useState(false);

  useEffect(() => {
    let cancelled = false;
    loadBusCartogram()
      .then((m) => {
        if (!cancelled) setLayout(m);
      })
      .catch((err) => {
        console.error("Failed to load bus network", err);
        if (!cancelled) setError(true);
      });
    return () => {
      cancelled = true;
    };
  }, []);

  if (!layout && !error) {
    return (
      <main className="relative flex h-dvh w-full items-center justify-center bg-black">
        <div className="flex flex-col items-center gap-3 text-white/70">
          <span className="h-6 w-6 animate-spin rounded-full border-2 border-white/20 border-t-white/80" />
          <span className="text-xs uppercase tracking-[0.3em]">Loading transport network</span>
        </div>
      </main>
    );
  }

  if (error || !layout) {
    return (
      <main className="relative flex h-dvh w-full items-center justify-center bg-black">
        <span className="text-sm text-white/70">Couldn&apos;t load the transport network.</span>
      </main>
    );
  }

  return (
    <InteractionModeProvider layout={layout}>
      <DetailInner layout={layout} />
    </InteractionModeProvider>
  );
}

function DetailInner({ layout }: { layout: MDSLayout }) {
  const [moment, setMoment] = useState({
    label: layout.buckets[0]?.display_label ?? "LOW-DELAY BASELINE",
    time: layout.buckets[0]?.timestamp_range ?? "05:00",
  });
  const last = useRef({ label: "", time: "" });

  const onMoment = useCallback((label: string, time: string) => {
    if (label !== last.current.label || time !== last.current.time) {
      last.current = { label, time };
      setMoment({ label, time });
    }
  }, []);

  return (
    <main className="relative h-dvh w-full overflow-hidden bg-black">
      <div className="absolute inset-0">
        <BusCanvas layout={layout} onMoment={onMoment} className="block h-full w-full" />
      </div>

      <header className="pointer-events-none absolute left-4 top-5 z-20 flex max-w-[12rem] flex-col gap-1.5 sm:left-5 sm:max-w-md">
        <h1 className="text-base font-semibold tracking-[0.2em] text-white drop-shadow-[0_2px_8px_rgba(0,0,0,0.9)] sm:text-2xl sm:tracking-[0.28em]">
          BREATHING CITY
        </h1>
        <p className="hidden text-[11px] leading-5 text-white/55 drop-shadow-[0_1px_6px_rgba(0,0,0,0.9)] sm:block">
          London bus and rail networks pulsing through baseline, peak, daytime, and evening delay states.
        </p>
      </header>

      <div className="pointer-events-none absolute right-4 top-5 z-20 flex max-w-[9.5rem] flex-col items-end gap-1 text-right sm:right-5 sm:max-w-[min(20rem,calc(100vw-2.5rem))]">
        <div className="text-[10px] font-semibold uppercase leading-4 tracking-[0.14em] text-white drop-shadow-[0_2px_8px_rgba(0,0,0,0.9)] sm:text-base sm:tracking-[0.22em]">
          {moment.label}
        </div>
        <div className="font-mono text-[10px] tracking-[0.14em] text-white/55 drop-shadow-[0_1px_6px_rgba(0,0,0,0.9)] sm:text-xs sm:tracking-[0.18em]">
          {moment.time}
        </div>
      </div>

      <footer className="absolute inset-x-0 bottom-0 z-20 flex flex-col gap-4 bg-gradient-to-t from-black/80 to-transparent px-6 pb-6 pt-10 sm:flex-row sm:items-end sm:gap-8">
        <InteractionControls layout={layout} />
        <div className="hidden sm:block">
          <Legend />
        </div>
      </footer>
    </main>
  );
}
