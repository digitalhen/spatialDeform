export function clamp01(v: number): number {
  return Math.max(0, Math.min(1, v));
}

/** Damped spring with a subtle settle — used for bucket transitions. */
export function springSnap(t: number): number {
  const x = clamp01(t);
  const response = 1 - Math.exp(-5.2 * x) * Math.cos(7.5 * x);
  const settle = x * x * (3 - 2 * x);
  return clamp01(response * 0.72 + settle * 0.28);
}
