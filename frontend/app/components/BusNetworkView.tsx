"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import BusCanvas from "./BusCanvas";
import Legend from "./Legend";
import Timeline from "./Timeline";
import { ClockProvider } from "@/lib/clock";
import { loadBusCartogram } from "@/lib/loadCity";
import type { MDSLayout } from "@/lib/types";

export default function BusNetworkView() {
  return (
    <ClockProvider>
      <DetailInner />
    </ClockProvider>
  );
}

function DetailInner() {
  const [layout, setLayout] = useState<MDSLayout | null>(null);
  const [error, setError] = useState(false);
  const [moment, setMoment] = useState({ time: "05:00", label: "LOW-DELAY BASELINE" });
  const last = useRef({ time: "", label: "" });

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

  const onMoment = useCallback((time: string, label: string) => {
    if (time !== last.current.time || label !== last.current.label) {
      last.current = { time, label };
      setMoment({ time, label });
    }
  }, []);

  return (
    <main className="relative h-dvh w-full overflow-hidden bg-black">
      <div className="absolute inset-0">
        <BusCanvas layout={layout} onMoment={onMoment} className="block h-full w-full" />
      </div>

      <header className="pointer-events-none absolute left-5 top-5 z-20 flex max-w-md flex-col gap-1.5">
        <h1 className="text-xl font-semibold tracking-[0.28em] text-white drop-shadow-[0_2px_8px_rgba(0,0,0,0.9)] sm:text-2xl">
          BREATHING CITY
        </h1>
        <p className="text-[11px] leading-5 text-white/55 drop-shadow-[0_1px_6px_rgba(0,0,0,0.9)]">
          London bus network pulsing with travel time from dawn to night.
        </p>
      </header>

      <div className="pointer-events-none absolute right-5 top-5 z-20 flex max-w-[min(20rem,calc(100vw-2.5rem))] flex-col items-end gap-1 text-right">
        <div className="text-sm font-semibold uppercase tracking-[0.22em] text-white drop-shadow-[0_2px_8px_rgba(0,0,0,0.9)] sm:text-base">
          {moment.label}
        </div>
        <div className="font-mono text-xs tracking-[0.18em] text-white/55 drop-shadow-[0_1px_6px_rgba(0,0,0,0.9)]">
          {moment.time}
        </div>
      </div>

      {(layout || error) && (
        <footer className="absolute inset-x-0 bottom-0 z-20 flex flex-col gap-4 bg-gradient-to-t from-black/80 to-transparent px-6 pb-6 pt-10 sm:flex-row sm:items-end sm:gap-8">
          <Timeline time={moment.time} label={moment.label} />
          <div className="hidden sm:block">
            <Legend />
          </div>
        </footer>
      )}

      {!layout && (
        <div className="absolute inset-0 z-30 flex items-center justify-center">
          <div className="flex flex-col items-center gap-3 text-white/70">
            {error ? (
              <span className="text-sm">Couldn&apos;t load the bus network.</span>
            ) : (
              <>
                <span className="h-6 w-6 animate-spin rounded-full border-2 border-white/20 border-t-white/80" />
                <span className="text-xs uppercase tracking-[0.3em]">Loading bus network</span>
              </>
            )}
          </div>
        </div>
      )}
    </main>
  );
}
