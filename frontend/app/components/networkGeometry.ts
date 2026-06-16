export interface GeomInfo {
  /** Starting line-vertex index for each edge's expanded segments. */
  edgeVertOffset: Int32Array;
  /** Total line-list vertices across all edges = sum 2*(points-1). */
  totalLineVerts: number;
  /** Bounding box (normalized space) over all polyline points. */
  bx0: number;
  by0: number;
  cw: number;
  ch: number;
}

export interface Projector {
  clipX(x: number): number;
  clipY(y: number): number;
}

/** Uniform-scale letterbox fit from normalized space to clip space. */
export function makeProjector(geom: GeomInfo, width: number, height: number, pad: number): Projector {
  const availW = width * (1 - 2 * pad);
  const availH = height * (1 - 2 * pad);
  const fit = Math.min(availW / geom.cw, availH / geom.ch);
  const offX = (width - geom.cw * fit) / 2;
  const offY = (height - geom.ch * fit) / 2;
  return {
    clipX: (x: number) => ((offX + (x - geom.bx0) * fit) / width) * 2 - 1,
    clipY: (y: number) => 1 - ((offY + (y - geom.by0) * fit) / height) * 2,
  };
}
