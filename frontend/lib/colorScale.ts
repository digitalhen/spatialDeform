/**
 * Maps normalized congestion (0 = free-flowing, 1 = gridlock) to the visual
 * properties of the glowing underlay. The white skeleton stays neutral; only
 * the glow beneath carries the hue, and the glow's length grows with driving
 * time.
 */

export interface GlowStyle {
  /** CSS rgb color for the glow. */
  color: string;
  /** Shadow blur radius (scaled by caller for canvas size). */
  blur: number;
  /** Glow alpha 0..1. */
  alpha: number;
  /** Line width multiplier. */
  width: number;
  /** Fraction of the edge that should glow (0..1), proportional to drive time. */
  length: number;
}

type RGB = [number, number, number];

// Warm ember ramp: deep maroon (calm) -> red -> red-orange -> hot amber
// (gridlock). Tuned for additive glow on pure black — dense / congested areas
// bloom toward white.
const STOPS: { at: number; rgb: RGB }[] = [
  { at: 0.0, rgb: [120, 20, 30] }, // deep maroon
  { at: 0.35, rgb: [225, 40, 50] }, // red
  { at: 0.7, rgb: [255, 90, 40] }, // red-orange
  { at: 1.0, rgb: [255, 180, 80] }, // hot amber
];

function clamp01(v: number): number {
  return v < 0 ? 0 : v > 1 ? 1 : v;
}

export function lerp(a: number, b: number, t: number): number {
  return a + (b - a) * t;
}

function rampRGB(c: number): RGB {
  const t = clamp01(c);
  for (let i = 0; i < STOPS.length - 1; i++) {
    const a = STOPS[i];
    const b = STOPS[i + 1];
    if (t <= b.at) {
      const f = (t - a.at) / (b.at - a.at || 1);
      return [
        Math.round(lerp(a.rgb[0], b.rgb[0], f)),
        Math.round(lerp(a.rgb[1], b.rgb[1], f)),
        Math.round(lerp(a.rgb[2], b.rgb[2], f)),
      ];
    }
  }
  return STOPS[STOPS.length - 1].rgb;
}

export function congestionColor(c: number): string {
  const [r, g, b] = rampRGB(c);
  return `rgb(${r}, ${g}, ${b})`;
}

/** Congestion color as normalized 0..1 RGB components (for WebGL vertex colors). */
export function congestionRGBFloat(c: number): [number, number, number] {
  const [r, g, b] = rampRGB(c);
  return [r / 255, g / 255, b / 255];
}

export function glowFor(c: number): GlowStyle {
  const t = clamp01(c);
  return {
    color: congestionColor(t),
    blur: lerp(5, 20, t),
    alpha: lerp(0.5, 1, t),
    width: lerp(1, 2.4, t),
    // Free-flowing edges glow as a short central nub; congested edges fill the
    // whole length. This is the "breathing" of driving time.
    length: lerp(0.12, 1, t),
  };
}

/** Stops used to render the detail-view legend gradient. */
export function legendStops(steps = 8): { offset: number; color: string }[] {
  const out: { offset: number; color: string }[] = [];
  for (let i = 0; i < steps; i++) {
    const t = i / (steps - 1);
    out.push({ offset: t, color: congestionColor(t) });
  }
  return out;
}
