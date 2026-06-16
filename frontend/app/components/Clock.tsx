"use client";

import { useEffect, useRef } from "react";
import { useClock } from "@/lib/clock";
import { sampleClock } from "@/lib/sample";

const R = 42;
const C = 2 * Math.PI * R;

export default function Clock({ stepTimes }: { stepTimes: string[] }) {
  const { subscribe } = useClock();
  const arcRef = useRef<SVGCircleElement | null>(null);
  const textRef = useRef<HTMLSpanElement | null>(null);

  useEffect(() => {
    return subscribe((p) => {
      if (arcRef.current) arcRef.current.style.strokeDashoffset = `${C * (1 - p)}`;
      if (textRef.current) textRef.current.textContent = sampleClock(stepTimes, p);
    });
  }, [subscribe, stepTimes]);

  return (
    <div className="pointer-events-none relative h-28 w-28">
      <svg viewBox="0 0 100 100" className="h-full w-full -rotate-90">
        <defs>
          <linearGradient id="clockGrad" x1="0" y1="0" x2="1" y2="1">
            <stop offset="0%" stopColor="rgb(225,40,50)" />
            <stop offset="50%" stopColor="rgb(255,90,40)" />
            <stop offset="100%" stopColor="rgb(255,180,80)" />
          </linearGradient>
        </defs>
        <circle cx="50" cy="50" r={R} fill="none" stroke="rgba(255,255,255,0.12)" strokeWidth="2" />
        <circle
          ref={arcRef}
          cx="50"
          cy="50"
          r={R}
          fill="none"
          stroke="url(#clockGrad)"
          strokeWidth="2.5"
          strokeLinecap="round"
          strokeDasharray={C}
          strokeDashoffset={C}
        />
      </svg>
      <span
        ref={textRef}
        className="absolute inset-0 flex items-center justify-center font-mono text-base tracking-wider text-white/90"
      >
        --:--
      </span>
    </div>
  );
}
