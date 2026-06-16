"use client";

import {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useMemo,
  useRef,
  useState,
  type ReactNode,
} from "react";

/** Seconds for one full morning -> evening loop. */
export const DAY_DURATION = 24;

type Subscriber = (progress: number) => void;

interface ClockContextValue {
  /** Subscribe a per-frame callback; returns an unsubscribe fn. Fires once immediately. */
  subscribe: (fn: Subscriber) => () => void;
  getProgress: () => number;
  playing: boolean;
  play: () => void;
  pause: () => void;
  toggle: () => void;
  seek: (p: number) => void;
}

const ClockContext = createContext<ClockContextValue | null>(null);

function prefersReducedMotion(): boolean {
  return (
    typeof window !== "undefined" &&
    window.matchMedia("(prefers-reduced-motion: reduce)").matches
  );
}

/**
 * A single native requestAnimationFrame loop is the shared master clock. All
 * canvases/UI subscribe to it, so the whole app runs on one loop with zero
 * animation-library overhead.
 */
export function ClockProvider({ children }: { children: ReactNode }) {
  const reduced = prefersReducedMotion();
  const progress = useRef(reduced ? 0.33 : 0);
  const playingRef = useRef(!reduced);
  const dirty = useRef(true);
  const subs = useRef<Set<Subscriber>>(new Set());
  const [playing, setPlaying] = useState(!reduced);

  useEffect(() => {
    let raf = 0;
    let last = performance.now();
    const loop = (now: number) => {
      const dt = (now - last) / 1000;
      last = now;
      if (playingRef.current) {
        progress.current = (progress.current + dt / DAY_DURATION) % 1;
        dirty.current = true;
      }
      if (dirty.current) {
        const p = progress.current;
        for (const fn of subs.current) fn(p);
        dirty.current = false;
      }
      raf = requestAnimationFrame(loop);
    };
    raf = requestAnimationFrame(loop);
    return () => cancelAnimationFrame(raf);
  }, []);

  const subscribe = useCallback((fn: Subscriber) => {
    subs.current.add(fn);
    fn(progress.current);
    return () => {
      subs.current.delete(fn);
    };
  }, []);
  const getProgress = useCallback(() => progress.current, []);
  const play = useCallback(() => {
    playingRef.current = true;
    setPlaying(true);
  }, []);
  const pause = useCallback(() => {
    playingRef.current = false;
    setPlaying(false);
  }, []);
  const toggle = useCallback(() => {
    playingRef.current = !playingRef.current;
    setPlaying(playingRef.current);
  }, []);
  const seek = useCallback((p: number) => {
    progress.current = Math.max(0, Math.min(1, p));
    playingRef.current = false;
    dirty.current = true;
    setPlaying(false);
  }, []);

  const value = useMemo<ClockContextValue>(
    () => ({ subscribe, getProgress, playing, play, pause, toggle, seek }),
    [subscribe, getProgress, playing, play, pause, toggle, seek],
  );

  return <ClockContext.Provider value={value}>{children}</ClockContext.Provider>;
}

export function useClock(): ClockContextValue {
  const ctx = useContext(ClockContext);
  if (!ctx) throw new Error("useClock must be used within a ClockProvider");
  return ctx;
}
