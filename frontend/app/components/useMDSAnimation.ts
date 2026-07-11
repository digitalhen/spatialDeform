"use client";

import { useEffect, useRef, type MutableRefObject, type RefObject } from "react";
import type { BucketBracket } from "@/lib/sampleBucketBracket";
import { springSnap } from "@/lib/springSnap";
import type { MDSLayout } from "@/lib/types";
import type { NetworkMode } from "@/lib/types";
import { applyView, clipRadiusPx, screenToClip, type Viewport } from "@/lib/viewport";
import { makeProjector, type GeomInfo, type Projector } from "./networkGeometry";
import type { CongestionRenderer } from "./networkGLRenderer";

export interface InspectHit {
  kind: "stop" | "route";
  nodeIndex?: number;
  edgeIndex?: number;
  name: string;
  routes: string[];
  mode: NetworkMode;
  delaySeconds?: number;
  status?: string;
  available?: boolean;
  clientX: number;
  clientY: number;
}

interface Options {
  viewportRef?: RefObject<Viewport>;
  rerenderRef?: MutableRefObject<(() => void) | null>;
  inspectRef?: MutableRefObject<((clientX: number, clientY: number) => InspectHit | null) | null>;
  subscribeBracket?: (fn: (bracket: BucketBracket) => void) => () => void;
  onMoment?: (time: string, label: string) => void;
}

function distToSegment(
  px: number,
  py: number,
  ax: number,
  ay: number,
  bx: number,
  by: number,
): number {
  const abx = bx - ax;
  const aby = by - ay;
  const apx = px - ax;
  const apy = py - ay;
  const denom = abx * abx + aby * aby || 1;
  const t = Math.max(0, Math.min(1, (apx * abx + apy * aby) / denom));
  const cx = ax + abx * t;
  const cy = ay + aby * t;
  return Math.hypot(px - cx, py - cy);
}

function clamp01(v: number): number {
  return Math.max(0, Math.min(1, v));
}

function visualCongestion(c: number, intensity: number): number {
  const gain = 0.28 + intensity * 1.22;
  return clamp01(Math.pow(clamp01(c) * gain, 0.82));
}

/**
 * Detail renderer for precomputed MDS travel-time layouts. Congestion is
 * interpolated between temporal bucket snapshots with spring easing.
 */
export function useMDSAnimation(
  canvasRef: RefObject<HTMLCanvasElement | null>,
  layout: MDSLayout | null,
  options: Options = {},
) {
  const { viewportRef, rerenderRef, inspectRef, subscribeBracket, onMoment } = options;

  const onMomentRef = useRef(onMoment);
  useEffect(() => {
    onMomentRef.current = onMoment;
  }, [onMoment]);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || !layout || !subscribeBracket) return;

    const {
      steps,
      n: N,
      edges,
      geoNodes,
      geom,
      streetGeom,
      streetWarpOffsets,
      warpOffsets,
      congestion,
      nodeNames,
      edgeRoutes,
      edgeModes,
      edgeCurrentStatus,
      edgeDelaySeconds,
      nodeRoutes,
      nodeModes,
    } = layout;
    const E = geom.length;

    const edgeVertOffset = new Int32Array(E);
    let totalLineVerts = 0;
    for (let i = 0; i < E; i++) {
      edgeVertOffset[i] = totalLineVerts;
      const k = geom[i].length;
      totalLineVerts += Math.max(0, k - 1) * 2;
    }
    let totalStreetLineVerts = 0;
    const streetPointOffset = new Int32Array(streetGeom.length);
    let totalStreetPoints = 0;
    for (let i = 0; i < streetGeom.length; i++) {
      const pts = streetGeom[i];
      streetPointOffset[i] = totalStreetPoints;
      totalStreetPoints += pts.length;
      totalStreetLineVerts += Math.max(0, pts.length - 1) * 2;
    }

    let bx0 = Infinity;
    let by0 = Infinity;
    let bx1 = -Infinity;
    let by1 = -Infinity;
    for (const offsets of warpOffsets.length ? warpOffsets : [new Float32Array(geoNodes.length)]) {
      for (let i = 0; i < geoNodes.length; i += 2) {
        const x = geoNodes[i] + offsets[i];
        const y = geoNodes[i + 1] + offsets[i + 1];
        if (x < bx0) bx0 = x;
        if (y < by0) by0 = y;
        if (x > bx1) bx1 = x;
        if (y > by1) by1 = y;
      }
    }
    for (const pts of streetGeom) {
      for (const pt of pts) {
        if (pt.x < bx0) bx0 = pt.x;
        if (pt.y < by0) by0 = pt.y;
        if (pt.x > bx1) bx1 = pt.x;
        if (pt.y > by1) by1 = pt.y;
      }
    }
    if (!isFinite(bx0)) {
      bx0 = 0;
      by0 = 0;
      bx1 = 1;
      by1 = 1;
    }
    const geomInfo: GeomInfo = {
      edgeVertOffset,
      totalLineVerts,
      bx0,
      by0,
      cw: bx1 - bx0 || 1,
      ch: by1 - by0 || 1,
    };

    const nodeClip = new Float32Array(N * 2);
    const nodeView = new Float32Array(N * 2);
    let width = canvas.getBoundingClientRect().width;
    let height = canvas.getBoundingClientRect().height;
    let dpr = Math.min(window.devicePixelRatio || 1, 1.5);
    let proj: Projector = makeProjector(geomInfo, width, height, 0.12);

    let renderer: CongestionRenderer | null = null;
    let destroyed = false;
    let loadedI = -1;
    let loadedJ = -1;
    let loadedGeometryI = -1;
    let loadedGeometryJ = -1;
    let lastTime = "";
    let lastLabel = "";
    let currentBracket: BucketBracket = {
      i: 0,
      j: 0,
      frac: 0,
      label: steps[0]?.label ?? "",
      time: steps[0]?.timestampRange ?? steps[0]?.timestamp ?? "",
      bucketIndex: 0,
    };

    const fillStreetPositions = (target: Float32Array, stepIndex: number) => {
      const offsets = streetWarpOffsets[stepIndex] ?? new Float32Array(totalStreetPoints * 2);
      let vi = 0;
      for (let i = 0; i < streetGeom.length; i++) {
        const pts = streetGeom[i];
        const pointBase = streetPointOffset[i];
        for (let s = 0; s < pts.length - 1; s++) {
          const p0 = pts[s];
          const k0 = (pointBase + s) * 2;
          const p1 = pts[s + 1];
          const k1 = k0 + 2;
          target[vi++] = proj.clipX(p0.x + offsets[k0]);
          target[vi++] = proj.clipY(p0.y + offsets[k0 + 1]);
          target[vi++] = proj.clipX(p1.x + offsets[k1]);
          target[vi++] = proj.clipY(p1.y + offsets[k1 + 1]);
        }
      }
    };

    const fillStep = (target: Float32Array, stepIndex: number) => {
      const cong = congestion[stepIndex];
      const intensity = steps[stepIndex]?.visualIntensity ?? 0.5;
      for (let i = 0; i < E; i++) {
        const c = visualCongestion(cong ? cong[i] : 0, intensity);
        const start = edgeVertOffset[i];
        const end = i + 1 < E ? edgeVertOffset[i + 1] : totalLineVerts;
        for (let v = start; v < end; v++) target[v] = c;
      }
    };

    const applyViewportToNodes = (vp: Viewport) => {
      for (let i = 0; i < N; i++) {
        const [vx, vy] = applyView(nodeClip[i * 2], nodeClip[i * 2 + 1], vp);
        nodeView[i * 2] = vx;
        nodeView[i * 2 + 1] = vy;
      }
    };

    const fillNodePositions = (fromIndex: number, toIndex: number, frac: number) => {
      if (!renderer) return;
      const from = warpOffsets[fromIndex] ?? new Float32Array(N * 2);
      const to = warpOffsets[toIndex] ?? from;
      const nodePos = renderer.nodePos;
      for (let i = 0; i < N; i++) {
        const k = i * 2;
        const dx = from[k] + (to[k] - from[k]) * frac;
        const dy = from[k + 1] + (to[k + 1] - from[k + 1]) * frac;
        const x = geoNodes[k] + dx;
        const y = geoNodes[k + 1] + dy;
        nodeClip[k] = proj.clipX(x);
        nodeClip[k + 1] = proj.clipY(y);
        nodePos[i * 2] = nodeClip[i * 2];
        nodePos[i * 2 + 1] = nodeClip[i * 2 + 1];
      }
      renderer.uploadNodes();
    };

    const fillRoutePositions = (target: Float32Array, stepIndex: number) => {
      const offsets = warpOffsets[stepIndex] ?? new Float32Array(N * 2);
      for (let i = 0; i < E; i++) {
        const pts = geom[i];
        let vi = edgeVertOffset[i] * 2;
        const a = edges[i * 2];
        const b = edges[i * 2 + 1];
        const adx = offsets[a * 2];
        const ady = offsets[a * 2 + 1];
        const bdx = offsets[b * 2];
        const bdy = offsets[b * 2 + 1];
        for (let s = 0; s < pts.length - 1; s++) {
          const p0 = pts[s];
          const x0 = p0.x + adx + (bdx - adx) * p0.t;
          const y0 = p0.y + ady + (bdy - ady) * p0.t;
          const p1 = pts[s + 1];
          const x1 = p1.x + adx + (bdx - adx) * p1.t;
          const y1 = p1.y + ady + (bdy - ady) * p1.t;
          target[vi++] = proj.clipX(x0);
          target[vi++] = proj.clipY(y0);
          target[vi++] = proj.clipX(x1);
          target[vi++] = proj.clipY(y1);
        }
      }
    };

    const fillGeometryPair = (fromIndex: number, toIndex: number) => {
      if (!renderer) return;
      fillRoutePositions(renderer.linePosFloor, fromIndex);
      fillRoutePositions(renderer.linePosCeil, toIndex);
      fillStreetPositions(renderer.streetLinePosFloor, fromIndex);
      fillStreetPositions(renderer.streetLinePosCeil, toIndex);
      renderer.uploadPositions();
      renderer.uploadStreetPositions();
      loadedGeometryI = fromIndex;
      loadedGeometryJ = toIndex;
    };

    const frame = (b: BucketBracket) => {
      if (!renderer || width === 0 || height === 0) return;
      currentBracket = b;
      const vp = viewportRef?.current ?? { scale: 1, panX: 0, panY: 0 };

      if (b.i !== loadedI || b.j !== loadedJ) {
        fillStep(renderer.cFloor, b.i);
        fillStep(renderer.cCeil, b.j);
        renderer.uploadColors();
        loadedI = b.i;
        loadedJ = b.j;
      }
      if (b.i !== loadedGeometryI || b.j !== loadedGeometryJ) {
        fillGeometryPair(b.i, b.j);
      }

      const f = springSnap(b.frac);
      fillNodePositions(b.i, b.j, f);
      renderer.setFrac(f);
      renderer.setView(vp.scale, vp.panX, vp.panY);
      renderer.setCenter(0, 0);
      renderer.setScale(1);

      const pointSize = Math.min(10, 3 + vp.scale * 0.35);
      renderer.setNodes(pointSize, 0);
      applyViewportToNodes(vp);
      renderer.render();

      if (onMomentRef.current && (b.time !== lastTime || b.label !== lastLabel)) {
        lastTime = b.time;
        lastLabel = b.label;
        onMomentRef.current(b.label, b.time);
      }
    };

    const measure = () => {
      const rect = canvas.getBoundingClientRect();
      width = rect.width;
      height = rect.height;
      dpr = Math.min(window.devicePixelRatio || 1, 1.5);
      proj = makeProjector(geomInfo, width, height, 0.12);
    };

    const ro = new ResizeObserver(() => {
      measure();
      renderer?.resize(width, height, dpr);
      loadedGeometryI = -1;
      loadedGeometryJ = -1;
      frame(currentBracket);
    });
    ro.observe(canvas);

    if (inspectRef) {
      inspectRef.current = (clientX, clientY) => {
        const rect = canvas.getBoundingClientRect();
        const vp = viewportRef?.current ?? { scale: 1, panX: 0, panY: 0 };
        if (vp.scale < 1.2) return null;

        const { x, y } = screenToClip(clientX, clientY, rect);
        const stopRadius = clipRadiusPx(14, rect, vp.scale);
        let bestNode = -1;
        let bestNodeD = stopRadius;

        for (let i = 0; i < N; i++) {
          const dx = nodeView[i * 2] - x;
          const dy = nodeView[i * 2 + 1] - y;
          const d = Math.hypot(dx, dy);
          if (d < bestNodeD) {
            bestNodeD = d;
            bestNode = i;
          }
        }

        if (bestNode >= 0) {
          const routes = nodeRoutes[bestNode] ?? [];
          return {
            kind: "stop",
            nodeIndex: bestNode,
            name: nodeNames[bestNode] ?? (nodeModes[bestNode] === "bus" ? "Bus stop" : "Rail station"),
            routes,
            mode: nodeModes[bestNode] ?? "bus",
            clientX,
            clientY,
          };
        }

        if (vp.scale < 4) return null;

        const linePosFloor = renderer?.linePosFloor;
        const linePosCeil = renderer?.linePosCeil;
        if (!linePosFloor || !linePosCeil) return null;

        const routeRadius = clipRadiusPx(8, rect, vp.scale);
        const geometryFrac = springSnap(currentBracket.frac);
        let bestEdge = -1;
        let bestEdgeD = routeRadius;
        for (let i = 0; i < E; i++) {
          const start = edgeVertOffset[i] * 2;
          const end = (i + 1 < E ? edgeVertOffset[i + 1] : totalLineVerts) * 2;
          for (let vi = start; vi < end; vi += 4) {
            const ax = applyView(
              linePosFloor[vi] + (linePosCeil[vi] - linePosFloor[vi]) * geometryFrac,
              linePosFloor[vi + 1] + (linePosCeil[vi + 1] - linePosFloor[vi + 1]) * geometryFrac,
              vp,
            );
            const bx = applyView(
              linePosFloor[vi + 2] + (linePosCeil[vi + 2] - linePosFloor[vi + 2]) * geometryFrac,
              linePosFloor[vi + 3] + (linePosCeil[vi + 3] - linePosFloor[vi + 3]) * geometryFrac,
              vp,
            );
            const d = distToSegment(x, y, ax[0], ax[1], bx[0], bx[1]);
            if (d < bestEdgeD) {
              bestEdgeD = d;
              bestEdge = i;
            }
          }
        }

        if (bestEdge >= 0) {
          const routes = edgeRoutes[bestEdge] ?? [];
          const mode = edgeModes[bestEdge] ?? "bus";
          const fromDelay = edgeDelaySeconds[currentBracket.i]?.[bestEdge] ?? 0;
          const toDelay = edgeDelaySeconds[currentBracket.j]?.[bestEdge] ?? fromDelay;
          const delaySeconds = fromDelay + (toDelay - fromDelay) * currentBracket.frac;
          const currentStatus = edgeCurrentStatus[bestEdge];
          return {
            kind: "route",
            edgeIndex: bestEdge,
            name: routes.length
              ? `${modeLabel(mode)} ${routes.join(", ")}`
              : mode === "bus" ? "Bus route" : "Rail segment",
            routes,
            mode,
            delaySeconds,
            status: currentStatus?.description,
            available: currentStatus?.available,
            clientX,
            clientY,
          };
        }

        return null;
      };
    }

    let unsubscribe: (() => void) | null = null;
    import("./networkGLRenderer")
      .then(({ createCongestionRenderer }) =>
        createCongestionRenderer(canvas, totalLineVerts, N, width, height, dpr, totalStreetLineVerts),
      )
      .then((r) => {
        if (destroyed) {
          r.destroy();
          return;
        }
        renderer = r;
        for (let i = 0; i < E; i++) {
          const value = edgeModes[i] === "tube" ? 1 : 0;
          const start = edgeVertOffset[i];
          const end = i + 1 < E ? edgeVertOffset[i + 1] : totalLineVerts;
          for (let vertex = start; vertex < end; vertex++) {
            r.isUnderground[vertex] = value;
          }
        }
        r.uploadModes();
        fillGeometryPair(currentBracket.i, currentBracket.j);
        fillNodePositions(currentBracket.i, currentBracket.j, springSnap(currentBracket.frac));
        unsubscribe = subscribeBracket(frame);
        if (rerenderRef) {
          rerenderRef.current = () => frame(currentBracket);
        }
      })
      .catch((err) => console.error("MDS renderer init failed", err));

    return () => {
      destroyed = true;
      if (inspectRef) inspectRef.current = null;
      if (rerenderRef) rerenderRef.current = null;
      unsubscribe?.();
      ro.disconnect();
      renderer?.destroy();
      renderer = null;
    };
  }, [canvasRef, layout, subscribeBracket, viewportRef, rerenderRef, inspectRef]);
}

function modeLabel(mode: NetworkMode): string {
  if (mode === "elizabeth-line") return "Elizabeth line";
  if (mode === "dlr") return "DLR";
  if (mode === "overground") return "Overground";
  if (mode === "tube") return "Tube";
  if (mode === "rail") return "Rail";
  return "Route";
}
