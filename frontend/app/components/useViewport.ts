"use client";

import { useEffect, useRef, type RefObject } from "react";
import {
  DEFAULT_VIEWPORT,
  panBy,
  screenDeltaToClip,
  screenToClip,
  zoomAt,
  type Viewport,
} from "@/lib/viewport";

interface Options {
  onChange?: () => void;
  onHover?: (clientX: number, clientY: number) => void;
  onLeave?: () => void;
}

/**
 * Wheel / drag / pinch pan-zoom on the network canvas. Viewport state lives in a
 * ref so the animation loop can read it without React re-renders each frame.
 */
export function useViewport(
  canvasRef: RefObject<HTMLCanvasElement | null>,
  options: Options = {},
) {
  const viewportRef = useRef<Viewport>({ ...DEFAULT_VIEWPORT });
  const onChangeRef = useRef(options.onChange);
  const onHoverRef = useRef(options.onHover);
  const onLeaveRef = useRef(options.onLeave);

  useEffect(() => {
    onChangeRef.current = options.onChange;
    onHoverRef.current = options.onHover;
    onLeaveRef.current = options.onLeave;
  }, [options.onChange, options.onHover, options.onLeave]);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;

    let dragging = false;
    let lastX = 0;
    let lastY = 0;
    let pinchDist = 0;
    let pinchMid = { x: 0, y: 0 };
    let hoverRaf = 0;
    let hoverX = 0;
    let hoverY = 0;

    const notify = () => onChangeRef.current?.();

    const scheduleHover = (clientX: number, clientY: number) => {
      hoverX = clientX;
      hoverY = clientY;
      if (hoverRaf) return;
      hoverRaf = requestAnimationFrame(() => {
        hoverRaf = 0;
        onHoverRef.current?.(hoverX, hoverY);
      });
    };

    const onWheel = (e: WheelEvent) => {
      e.preventDefault();
      const rect = canvas.getBoundingClientRect();
      const anchor = screenToClip(e.clientX, e.clientY, rect);
      const factor = Math.exp(-e.deltaY * 0.0015);
      viewportRef.current = zoomAt(viewportRef.current, factor, anchor.x, anchor.y);
      notify();
    };

    const onPointerDown = (e: PointerEvent) => {
      if (e.button !== 0) return;
      dragging = true;
      lastX = e.clientX;
      lastY = e.clientY;
      canvas.setPointerCapture(e.pointerId);
    };

    const onPointerMove = (e: PointerEvent) => {
      if (dragging) {
        const rect = canvas.getBoundingClientRect();
        const d = screenDeltaToClip(e.clientX - lastX, e.clientY - lastY, rect);
        viewportRef.current = panBy(viewportRef.current, d.dx, d.dy);
        lastX = e.clientX;
        lastY = e.clientY;
        notify();
      }
      scheduleHover(e.clientX, e.clientY);
    };

    const onPointerUp = (e: PointerEvent) => {
      dragging = false;
      canvas.releasePointerCapture(e.pointerId);
    };

    const onDblClick = () => {
      viewportRef.current = { ...DEFAULT_VIEWPORT };
      notify();
    };

    const touchDist = (touches: TouchList) => {
      const [a, b] = [touches[0], touches[1]];
      const dx = a.clientX - b.clientX;
      const dy = a.clientY - b.clientY;
      return Math.hypot(dx, dy);
    };

    const touchMid = (touches: TouchList, rect: DOMRect) => {
      const [a, b] = [touches[0], touches[1]];
      return screenToClip((a.clientX + b.clientX) / 2, (a.clientY + b.clientY) / 2, rect);
    };

    const onTouchStart = (e: TouchEvent) => {
      if (e.touches.length === 2) {
        e.preventDefault();
        pinchDist = touchDist(e.touches);
        const rect = canvas.getBoundingClientRect();
        pinchMid = touchMid(e.touches, rect);
      }
    };

    const onTouchMove = (e: TouchEvent) => {
      if (e.touches.length !== 2 || pinchDist <= 0) return;
      e.preventDefault();
      const rect = canvas.getBoundingClientRect();
      const dist = touchDist(e.touches);
      const factor = dist / pinchDist;
      viewportRef.current = zoomAt(viewportRef.current, factor, pinchMid.x, pinchMid.y);
      pinchMid = touchMid(e.touches, rect);
      pinchDist = dist;
      notify();
    };

    const onTouchEnd = () => {
      pinchDist = 0;
    };

    canvas.addEventListener("wheel", onWheel, { passive: false });
    canvas.addEventListener("pointerdown", onPointerDown);
    canvas.addEventListener("pointermove", onPointerMove);
    canvas.addEventListener("pointerup", onPointerUp);
    canvas.addEventListener("pointercancel", onPointerUp);
    canvas.addEventListener("dblclick", onDblClick);
    canvas.addEventListener("touchstart", onTouchStart, { passive: false });
    canvas.addEventListener("touchmove", onTouchMove, { passive: false });
    canvas.addEventListener("touchend", onTouchEnd);
    canvas.addEventListener("pointerleave", () => onLeaveRef.current?.());

    return () => {
      canvas.removeEventListener("wheel", onWheel);
      canvas.removeEventListener("pointerdown", onPointerDown);
      canvas.removeEventListener("pointermove", onPointerMove);
      canvas.removeEventListener("pointerup", onPointerUp);
      canvas.removeEventListener("pointercancel", onPointerUp);
      canvas.removeEventListener("dblclick", onDblClick);
      canvas.removeEventListener("touchstart", onTouchStart);
      canvas.removeEventListener("touchmove", onTouchMove);
      canvas.removeEventListener("touchend", onTouchEnd);
    };
  }, [canvasRef]);

  const reset = () => {
    viewportRef.current = { ...DEFAULT_VIEWPORT };
    onChangeRef.current?.();
  };

  return { viewportRef, reset };
}
