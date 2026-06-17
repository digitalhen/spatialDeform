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
import { useClock } from "@/lib/clock";
import { bucketIdFromValue } from "@/lib/loadCity";
import {
  bucketHoldBracket,
  bucketTransitionBracket,
  sampleBucketBracket,
  type BucketBracket,
} from "@/lib/sampleBucketBracket";
import type { MDSLayout, TemporalBucketValue } from "@/lib/types";

export type InteractionMode = "animate" | "compare";

const TRANSITION_DURATION = 1.1;

interface InteractionContextValue {
  mode: InteractionMode;
  setMode: (mode: InteractionMode) => void;
  selectedBucketValue: TemporalBucketValue;
  selectBucket: (value: TemporalBucketValue) => void;
  subscribeBracket: (fn: (bracket: BucketBracket) => void) => () => void;
  bucketProgress: number;
}

const InteractionContext = createContext<InteractionContextValue | null>(null);

function prefersReducedMotion(): boolean {
  return (
    typeof window !== "undefined" &&
    window.matchMedia("(prefers-reduced-motion: reduce)").matches
  );
}

export function InteractionModeProvider({
  layout,
  children,
}: {
  layout: MDSLayout | null;
  children: ReactNode;
}) {
  const { subscribe, pause, play } = useClock();
  const reduced = prefersReducedMotion();
  const buckets = useMemo(() => layout?.buckets ?? [], [layout?.buckets]);

  const [mode, setModeState] = useState<InteractionMode>("animate");
  const [selectedBucketOverride, setSelectedBucketOverride] = useState<
    TemporalBucketValue | undefined
  >();
  const selectedBucketValue = useMemo<TemporalBucketValue>(
    () => selectedBucketOverride ?? buckets[0]?.value ?? "low_delay_baseline",
    [buckets, selectedBucketOverride],
  );
  const [bucketProgress, setBucketProgress] = useState(0);

  const bracketRef = useRef<BucketBracket>(
    buckets[0]
      ? bucketHoldBracket(buckets[0], 0)
      : { i: 0, j: 0, frac: 0, label: "", time: "", bucketIndex: 0 },
  );
  const subs = useRef(new Set<(bracket: BucketBracket) => void>());
  const transitionRef = useRef<{
    active: boolean;
    startMs: number;
    from: BucketBracket;
    toIndex: number;
  } | null>(null);

  const notify = useCallback((bracket: BucketBracket) => {
    bracketRef.current = bracket;
    for (const fn of subs.current) fn(bracket);
  }, []);

  const bucketIndexForValue = useCallback(
    (value: TemporalBucketValue) => {
      const bucketId = bucketIdFromValue(value);
      return Math.max(
        0,
        buckets.findIndex((b) => b.bucket_id === bucketId),
      );
    },
    [buckets],
  );

  const startTransition = useCallback(
    (toValue: TemporalBucketValue) => {
      if (!buckets.length) return;
      const toIndex = bucketIndexForValue(toValue);
      const toBucket = buckets[toIndex];
      if (!toBucket) return;

      transitionRef.current = {
        active: true,
        startMs: performance.now(),
        from: { ...bracketRef.current },
        toIndex,
      };
      setSelectedBucketOverride(toValue);
      notify(bucketTransitionBracket(bracketRef.current, toBucket, toIndex, 0));
    },
    [bucketIndexForValue, buckets, notify],
  );

  const setMode = useCallback(
    (next: InteractionMode) => {
      setModeState(next);
      if (next === "compare") {
        pause();
        startTransition(selectedBucketValue);
      } else {
        transitionRef.current = null;
        play();
      }
    },
    [pause, play, selectedBucketValue, startTransition],
  );

  const selectBucket = useCallback(
    (value: TemporalBucketValue) => {
      pause();
      startTransition(value);
    },
    [pause, startTransition],
  );

  useEffect(() => {
    if (!layout?.buckets.length) return;
    notify(bucketHoldBracket(layout.buckets[0], 0));
    if (reduced) pause();
  }, [layout, notify, pause, reduced]);

  useEffect(() => {
    if (mode !== "animate" || !buckets.length) return;
    return subscribe((p) => {
      if (transitionRef.current?.active) return;
      setBucketProgress(p);
      notify(sampleBucketBracket(buckets, p));
    });
  }, [mode, buckets, subscribe, notify]);

  useEffect(() => {
    if (mode !== "compare") return;

    let raf = 0;
    const tick = (now: number) => {
      const transition = transitionRef.current;
      if (!transition?.active || !buckets.length) {
        raf = requestAnimationFrame(tick);
        return;
      }

      const elapsed = (now - transition.startMs) / 1000;
      const progress = Math.min(1, elapsed / TRANSITION_DURATION);
      const toBucket = buckets[transition.toIndex];
      notify(bucketTransitionBracket(transition.from, toBucket, transition.toIndex, progress));

      if (progress >= 1) {
        transitionRef.current = null;
        notify(bucketHoldBracket(toBucket, transition.toIndex));
        setBucketProgress(transition.toIndex / Math.max(buckets.length, 1));
      }

      raf = requestAnimationFrame(tick);
    };

    raf = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf);
  }, [mode, buckets, notify]);

  const subscribeBracket = useCallback((fn: (bracket: BucketBracket) => void) => {
    subs.current.add(fn);
    fn(bracketRef.current);
    return () => {
      subs.current.delete(fn);
    };
  }, []);

  const value = useMemo<InteractionContextValue>(
    () => ({
      mode,
      setMode,
      selectedBucketValue,
      selectBucket,
      subscribeBracket,
      bucketProgress,
    }),
    [mode, setMode, selectedBucketValue, selectBucket, subscribeBracket, bucketProgress],
  );

  return <InteractionContext.Provider value={value}>{children}</InteractionContext.Provider>;
}

export function useInteractionMode(): InteractionContextValue {
  const ctx = useContext(InteractionContext);
  if (!ctx) throw new Error("useInteractionMode must be used within InteractionModeProvider");
  return ctx;
}
