"use client";

import { useEffect, useRef, type MutableRefObject, type RefObject } from "react";
import type { BucketBracket } from "@/lib/sampleBucketBracket";
import { springSnap } from "@/lib/springSnap";
import type { MDSLayout } from "@/lib/types";
import { applyView, clipRadiusPx, screenToClip, type Viewport } from "@/lib/viewport";
import { makeProjector, type GeomInfo, type Projector } from "./networkGeometry";
import type { CongestionRenderer } from "./networkGLRenderer";

export interface InspectHit {
  kind: "stop" | "route";
  nodeIndex?: number;
  edgeIndex?: number;
  name: string;
  routes: string[];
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

    const { steps, n: N, geoNodes, geom, streetGeom, congestion, nodeNames, edgeRoutes, nodeRoutes } =
      layout;
    const E = geom.length;

    const edgeVertOffset = new Int32Array(E);
    let totalLineVerts = 0;
    for (let i = 0; i < E; i++) {
      edgeVertOffset[i] = totalLineVerts;
      const k = geom[i].length;
      totalLineVerts += Math.max(0, k - 1) * 2;
    }
    let totalStreetLineVerts = 0;
    for (const pts of streetGeom) {
      totalStreetLineVerts += Math.max(0, pts.length - 1) * 2;
    }

    let bx0 = Infinity;
    let by0 = Infinity;
    let bx1 = -Infinity;
    let by1 = -Infinity;
    for (let i = 0; i < geoNodes.length; i += 2) {
      const x = geoNodes[i];
      const y = geoNodes[i + 1];
      if (x < bx0) bx0 = x;
      if (y < by0) by0 = y;
      if (x > bx1) bx1 = x;
      if (y > by1) by1 = y;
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

    const fillStreetPositions = () => {
      if (!renderer) return;
      let vi = 0;
      for (const pts of streetGeom) {
        for (let s = 0; s < pts.length - 1; s++) {
          renderer.streetLinePos[vi++] = proj.clipX(pts[s].x);
          renderer.streetLinePos[vi++] = proj.clipY(pts[s].y);
          renderer.streetLinePos[vi++] = proj.clipX(pts[s + 1].x);
          renderer.streetLinePos[vi++] = proj.clipY(pts[s + 1].y);
        }
      }
      renderer.uploadStreetPositions();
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

    const fillStreetAttachedPositions = () => {
      if (!renderer) return;
      const nodePos = renderer.nodePos;
      for (let i = 0; i < N; i++) {
        nodeClip[i * 2] = proj.clipX(geoNodes[i * 2]);
        nodeClip[i * 2 + 1] = proj.clipY(geoNodes[i * 2 + 1]);
        nodePos[i * 2] = nodeClip[i * 2];
        nodePos[i * 2 + 1] = nodeClip[i * 2 + 1];
      }
      renderer.uploadNodes();

      const linePos = renderer.linePos;
      for (let i = 0; i < E; i++) {
        const pts = geom[i];
        let vi = edgeVertOffset[i] * 2;
        for (let s = 0; s < pts.length - 1; s++) {
          linePos[vi++] = proj.clipX(pts[s].x);
          linePos[vi++] = proj.clipY(pts[s].y);
          linePos[vi++] = proj.clipX(pts[s + 1].x);
          linePos[vi++] = proj.clipY(pts[s + 1].y);
        }
      }
      renderer.uploadPositions();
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

      const f = springSnap(b.frac);
      renderer.setFrac(f);
      renderer.setView(vp.scale, vp.panX, vp.panY);
      renderer.setCenter(0, 0);
      const stateIntensity =
        (steps[b.i]?.visualIntensity ?? 0.5) +
        ((steps[b.j]?.visualIntensity ?? 0.5) - (steps[b.i]?.visualIntensity ?? 0.5)) * f;
      renderer.setScale(1 - stateIntensity * 0.06);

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
      fillStreetPositions();
      fillStreetAttachedPositions();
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
            name: nodeNames[bestNode] ?? "Bus stop",
            routes,
            clientX,
            clientY,
          };
        }

        if (vp.scale < 4) return null;

        const linePos = renderer?.linePos;
        if (!linePos) return null;

        const routeRadius = clipRadiusPx(8, rect, vp.scale);
        let bestEdge = -1;
        let bestEdgeD = routeRadius;
        for (let i = 0; i < E; i++) {
          const start = edgeVertOffset[i] * 2;
          const end = (i + 1 < E ? edgeVertOffset[i + 1] : totalLineVerts) * 2;
          for (let vi = start; vi < end; vi += 4) {
            const ax = applyView(linePos[vi], linePos[vi + 1], vp);
            const bx = applyView(linePos[vi + 2], linePos[vi + 3], vp);
            const d = distToSegment(x, y, ax[0], ax[1], bx[0], bx[1]);
            if (d < bestEdgeD) {
              bestEdgeD = d;
              bestEdge = i;
            }
          }
        }

        if (bestEdge >= 0) {
          const routes = edgeRoutes[bestEdge] ?? [];
          return {
            kind: "route",
            edgeIndex: bestEdge,
            name: routes.length ? `Route ${routes.join(", ")}` : "Bus route",
            routes,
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
        fillStreetPositions();
        fillStreetAttachedPositions();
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
