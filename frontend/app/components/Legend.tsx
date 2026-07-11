"use client";

import { useMemo } from "react";
import { legendStops } from "@/lib/colorScale";

export default function Legend() {
  const gradient = useMemo(() => {
    const stops = legendStops(8)
      .map((s) => `${s.color} ${(s.offset * 100).toFixed(0)}%`)
      .join(", ");
    return `linear-gradient(90deg, ${stops})`;
  }, []);

  return (
    <div className="flex flex-col gap-2.5">
      <div
        className="h-2 w-44 rounded-full"
        style={{ background: gradient, boxShadow: "0 0 12px rgba(255,255,255,0.15)" }}
      />
      <div className="flex justify-between text-[10px] uppercase tracking-widest text-white/45">
        <span>Free flowing</span>
        <span>Gridlock</span>
      </div>
      <div className="flex items-center gap-2 text-[10px] uppercase tracking-widest text-white/55">
        <span className="h-0.5 w-8 bg-blue-500 shadow-[0_0_8px_rgba(59,130,246,0.9)]" />
        <span>Underground</span>
      </div>
    </div>
  );
}
