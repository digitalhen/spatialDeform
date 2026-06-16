"use client";

import { useEffect, useRef, type MutableRefObject, type RefObject } from "react";
import { useClock } from "@/lib/clock";
import { sampleTimeBracket } from "@/lib/sample";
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

function springSnap(t: number): number {
  const x = clamp01(t);
  const response = 1 - Math.exp(-5.2 * x) * Math.cos(7.5 * x);
  const settle = x * x * (3 - 2 * x);
  return clamp01(response * 0.72 + settle * 0.28);
}

function visualCongestion(c: number, intensity: number): number {
  const gain = 0.28 + intensity * 1.22;
  return clamp01(Math.pow(clamp01(c) * gain, 0.82));
}

/**
 * Detail renderer for precomputed MDS travel-time layouts. Node *positions* are
 * baked per timeframe so visual distance ~ travel time. Supports free pan/zoom
 * to inspect individual stops and routes.
 */
export function useMDSAnimation(
  canvasRef: RefObject<HTMLCanvasElement | null>,
  layout: MDSLayout | null,
  options: Options = {},
) {
  const { subscribe, getProgress } = useClock();
  const { viewportRef, rerenderRef, inspectRef, onMoment } = options;

  const onMomentRef = useRef(onMoment);
  useEffect(() => {
    onMomentRef.current = onMoment;
  }, [onMoment]);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || !layout) return;

    const { steps, n: N, edges, geoNodes, geom, streetGeom, layouts, congestion, nodeNames, edgeRoutes, nodeRoutes } =
      layout;
    const E = geom.length;
    const S = steps.length;
    const pad = 0.12;

    const edgeVertOffset = new Int32Array(E);
    let totalLineVerts = 0;
    let maxPts = 2;
    for (let i = 0; i < E; i++) {
      edgeVertOffset[i] = totalLineVerts;
      const k = geom[i].length;
      totalLineVerts += Math.max(0, k - 1) * 2;
      if (k > maxPts) maxPts = k;
    }
    let totalStreetLineVerts = 0;
    for (const pts of streetGeom) {
      totalStreetLineVerts += Math.max(0, pts.length - 1) * 2;
    }

    let bx0 = Infinity;
    let by0 = Infinity;
    let bx1 = -Infinity;
    let by1 = -Infinity;
    for (const step of layouts) {
      for (let i = 0; i < step.length; i += 2) {
        const x = step[i];
        const y = step[i + 1];
        if (x < bx0) bx0 = x;
        if (y < by0) by0 = y;
        if (x > bx1) bx1 = x;
        if (y > by1) by1 = y;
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

    const px = new Float64Array(N);
    const py = new Float64Array(N);
    const nodeClip = new Float32Array(N * 2);
    const nodeView = new Float32Array(N * 2);
    const scratchX = new Float64Array(maxPts);
    const scratchY = new Float64Array(maxPts);

    let width = canvas.getBoundingClientRect().width;
    let height = canvas.getBoundingClientRect().height;
    let dpr = Math.min(window.devicePixelRatio || 1, 1.5);
    let proj: Projector = makeProjector(geomInfo, width, height, pad);

    let renderer: CongestionRenderer | null = null;
    let destroyed = false;
    let loadedI = -1;
    let lastTime = "";
    let lastLabel = "";

    const bracket = (p: number) => {
      if (S <= 1) {
        return { i: 0, j: 0, frac: 0, time: steps[0]?.t ?? "", label: steps[0]?.label ?? "" };
      }
      const sampled = sampleTimeBracket(steps.map((step) => step.t), p);
      const i = sampled?.i ?? 0;
      const j = sampled?.j ?? 0;
      const frac = sampled?.frac ?? 0;
      const cur = frac < 0.5 ? steps[i] : steps[j];
      return { i, j, frac, time: sampled?.time ?? cur.t, label: cur.label };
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

    const frame = (p: number) => {
      if (!renderer || width === 0 || height === 0) return;
      const b = bracket(p);
      const vp = viewportRef?.current ?? { scale: 1, panX: 0, panY: 0 };

      if (b.i !== loadedI) {
        fillStep(renderer.cFloor, b.i);
        fillStep(renderer.cCeil, b.j);
        renderer.uploadColors();
        loadedI = b.i;
      }
      const f = springSnap(b.frac);
      renderer.setFrac(f);
      renderer.setView(vp.scale, vp.panX, vp.panY);
      renderer.setCenter(0, 0);
      const stateIntensity =
        (steps[b.i]?.visualIntensity ?? 0.5) +
        ((steps[b.j]?.visualIntensity ?? 0.5) - (steps[b.i]?.visualIntensity ?? 0.5)) * f;
      renderer.setScale(1 + stateIntensity * 0.055);

      const pointSize = Math.min(10, 3 + vp.scale * 0.35);
      renderer.setNodes(pointSize, 0);

      const from = layouts[b.i];
      const to = layouts[b.j];
      for (let i = 0; i < N; i++) {
        px[i] = from[i * 2] + (to[i * 2] - from[i * 2]) * f;
        py[i] = from[i * 2 + 1] + (to[i * 2 + 1] - from[i * 2 + 1]) * f;
        nodeClip[i * 2] = proj.clipX(px[i]);
        nodeClip[i * 2 + 1] = proj.clipY(py[i]);
      }
      applyViewportToNodes(vp);

      const nodePos = renderer.nodePos;
      for (let i = 0; i < N; i++) {
        nodePos[i * 2] = nodeClip[i * 2];
        nodePos[i * 2 + 1] = nodeClip[i * 2 + 1];
      }
      renderer.uploadNodes();

      const linePos = renderer.linePos;
      for (let i = 0; i < E; i++) {
        const pts = geom[i];
        const k = pts.length;
        if (k < 2) continue;
        const a = edges[i * 2];
        const c = edges[i * 2 + 1];
        const Ax = px[a];
        const Ay = py[a];
        const Bx = px[c];
        const By = py[c];
        const geoAx = geoNodes[a * 2];
        const geoAy = geoNodes[a * 2 + 1];
        const geoBx = geoNodes[c * 2];
        const geoBy = geoNodes[c * 2 + 1];
        const dAx = Ax - geoAx;
        const dAy = Ay - geoAy;
        const dBx = Bx - geoBx;
        const dBy = By - geoBy;
        for (let j = 0; j < k; j++) {
          const t = pts[j].t;
          const dx = dAx + (dBx - dAx) * t;
          const dy = dAy + (dBy - dAy) * t;
          scratchX[j] = proj.clipX(pts[j].x + dx);
          scratchY[j] = proj.clipY(pts[j].y + dy);
        }
        let vi = edgeVertOffset[i] * 2;
        for (let s = 0; s < k - 1; s++) {
          linePos[vi++] = scratchX[s];
          linePos[vi++] = scratchY[s];
          linePos[vi++] = scratchX[s + 1];
          linePos[vi++] = scratchY[s + 1];
        }
      }
      renderer.uploadPositions();
      renderer.render();

      if (onMomentRef.current && (b.time !== lastTime || b.label !== lastLabel)) {
        lastTime = b.time;
        lastLabel = b.label;
        onMomentRef.current(b.time, b.label);
      }
    };

    const measure = () => {
      const rect = canvas.getBoundingClientRect();
      width = rect.width;
      height = rect.height;
      dpr = Math.min(window.devicePixelRatio || 1, 1.5);
      proj = makeProjector(geomInfo, width, height, pad);
    };

    const ro = new ResizeObserver(() => {
      measure();
      renderer?.resize(width, height, dpr);
      fillStreetPositions();
      frame(getProgress());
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
        unsubscribe = subscribe(frame);
        if (rerenderRef) {
          rerenderRef.current = () => frame(getProgress());
        }
        frame(getProgress());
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
  }, [canvasRef, layout, subscribe, getProgress, viewportRef, rerenderRef, inspectRef]);
}
