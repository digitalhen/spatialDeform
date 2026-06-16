export interface Viewport {
  /** 1 = fit to canvas; >1 zooms in. */
  scale: number;
  /** Clip-space pan offset applied after scaling. */
  panX: number;
  panY: number;
}

export const DEFAULT_VIEWPORT: Viewport = { scale: 1, panX: 0, panY: 0 };

const MIN_SCALE = 1;
const MAX_SCALE = 120;

export function applyView(clipX: number, clipY: number, vp: Viewport): [number, number] {
  return [clipX * vp.scale + vp.panX, clipY * vp.scale + vp.panY];
}

export function zoomAt(
  vp: Viewport,
  factor: number,
  anchorX: number,
  anchorY: number,
): Viewport {
  const nextScale = Math.min(MAX_SCALE, Math.max(MIN_SCALE, vp.scale * factor));
  const ratio = nextScale / vp.scale;
  return {
    scale: nextScale,
    panX: anchorX - (anchorX - vp.panX) * ratio,
    panY: anchorY - (anchorY - vp.panY) * ratio,
  };
}

export function panBy(vp: Viewport, dx: number, dy: number): Viewport {
  return { ...vp, panX: vp.panX + dx, panY: vp.panY + dy };
}

export function screenToClip(
  clientX: number,
  clientY: number,
  rect: DOMRect,
): { x: number; y: number } {
  return {
    x: ((clientX - rect.left) / rect.width) * 2 - 1,
    y: 1 - ((clientY - rect.top) / rect.height) * 2,
  };
}

export function screenDeltaToClip(
  dx: number,
  dy: number,
  rect: DOMRect,
): { dx: number; dy: number } {
  return {
    dx: (dx / rect.width) * 2,
    dy: -(dy / rect.height) * 2,
  };
}

/** Clip-space radius matching ~`px` screen pixels at the current zoom. */
export function clipRadiusPx(px: number, rect: DOMRect, scale: number): number {
  const clipPerPx = 2 / rect.width;
  return (px * clipPerPx) / Math.max(scale, 1e-6);
}
