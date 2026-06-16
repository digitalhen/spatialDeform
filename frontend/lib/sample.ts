import { lerp } from "./colorScale";

/**
 * Continuous "HH:MM" clock for the day loop. Interpolates between step times;
 * the wrap from the last step back to the first advances forward through the
 * night so the clock never ticks backwards.
 */
export function sampleClock(stepTimes: string[], p: number): string {
  const bracket = sampleTimeBracket(stepTimes, p);
  return bracket ? bracket.time : "--:--";
}

export interface TimeBracket {
  i: number;
  j: number;
  frac: number;
  time: string;
}

export function sampleTimeBracket(stepTimes: string[], p: number): TimeBracket | null {
  const n = stepTimes.length;
  if (n === 0) return null;
  if (n === 1) return { i: 0, j: 0, frac: 0, time: stepTimes[0] };

  const mins = elapsedMinutes(stepTimes);
  const total = mins[n] || 1;
  const wrapped = ((p % 1) + 1) % 1;
  const cur = wrapped * total;

  let i = 0;
  while (i < n - 1 && cur >= mins[i + 1]) i++;
  const j = (i + 1) % n;
  const start = mins[i];
  const end = mins[i + 1];
  const frac = (cur - start) / Math.max(end - start, 1);

  return {
    i,
    j,
    frac,
    time: formatHM(lerp(start, end, frac) + parseHM(stepTimes[0])),
  };
}

function parseHM(s: string): number {
  const [h, m] = s.split(":").map(Number);
  return (h || 0) * 60 + (m || 0);
}

function elapsedMinutes(stepTimes: string[]): number[] {
  const raw = stepTimes.map(parseHM);
  if (raw.length === 0) return [0];

  const out = [0];
  let prev = raw[0];
  let elapsed = 0;
  for (let i = 1; i < raw.length; i++) {
    let cur = raw[i];
    while (cur <= prev) cur += 1440;
    elapsed += cur - prev;
    out.push(elapsed);
    prev = cur;
  }

  let end = raw[0] + 1440;
  while (end <= prev) end += 1440;
  out.push(elapsed + end - prev);
  return out;
}

function formatHM(mins: number): string {
  const wrapped = ((mins % 1440) + 1440) % 1440;
  const h = Math.floor(wrapped / 60);
  const m = Math.floor(wrapped % 60);
  return `${String(h).padStart(2, "0")}:${String(m).padStart(2, "0")}`;
}
