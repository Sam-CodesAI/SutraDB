"use client";

import { useEffect, useRef } from "react";

export interface SpatialMemoryCoreProps {
  /** Incrementing this counter fires a 3D retrieval beam wave from a cluster node. */
  pulseTrigger?: number;
  /** Optional external drag delta impulse injected from the Hero background container. */
  orbitRef?: React.MutableRefObject<{
    addImpulse: (dx: number, dy: number) => void;
    setPointer: (x: number, y: number, active: boolean) => void;
  } | null>;
  className?: string;
}

interface VecNode {
  x: number;
  y: number;
  z: number;
  tone: "brand" | "violet" | "amber";
  size: number;
  phase: number;
}

interface Edge {
  a: number;
  b: number;
  tone: "brand" | "violet" | "amber";
}

interface ProjectedNode {
  sx: number;
  sy: number;
  z: number;
  scale: number;
  depthAlpha: number;
  nodeIdx: number;
  node: VecNode;
}

interface PaletteColors {
  brand: [number, number, number];
  violet: [number, number, number];
  amber: [number, number, number];
  isLight: boolean;
}

function parseColorToRgb(raw: string, fallback: [number, number, number]): [number, number, number] {
  const value = raw.trim();
  if (value.startsWith("#")) {
    const hex = value.slice(1);
    if (hex.length === 6) {
      const r = Number.parseInt(hex.slice(0, 2), 16);
      const g = Number.parseInt(hex.slice(2, 4), 16);
      const b = Number.parseInt(hex.slice(4, 6), 16);
      if (Number.isFinite(r) && Number.isFinite(g) && Number.isFinite(b)) {
        return [r, g, b];
      }
    } else if (hex.length === 3) {
      const r = Number.parseInt(hex[0] + hex[0], 16);
      const g = Number.parseInt(hex[1] + hex[1], 16);
      const b = Number.parseInt(hex[2] + hex[2], 16);
      if (Number.isFinite(r) && Number.isFinite(g) && Number.isFinite(b)) {
        return [r, g, b];
      }
    }
  }
  const rgbMatch = value.match(/^rgba?\(\s*(\d{1,3})\s*,\s*(\d{1,3})\s*,\s*(\d{1,3})(?:\s*,\s*[\d.]+)?\s*\)$/i);
  if (rgbMatch) {
    const r = Number.parseInt(rgbMatch[1], 10);
    const g = Number.parseInt(rgbMatch[2], 10);
    const b = Number.parseInt(rgbMatch[3], 10);
    if (r <= 255 && g <= 255 && b <= 255) {
      return [r, g, b];
    }
  }
  return fallback;
}

function readPalette(): PaletteColors {
  if (typeof window === "undefined") {
    return {
      brand: [100, 216, 232],
      violet: [154, 140, 255],
      amber: [242, 183, 102],
      isLight: false,
    };
  }
  const styles = window.getComputedStyle(document.documentElement);
  return {
    brand: parseColorToRgb(styles.getPropertyValue("--brand"), [100, 216, 232]),
    violet: parseColorToRgb(styles.getPropertyValue("--violet"), [154, 140, 255]),
    amber: parseColorToRgb(styles.getPropertyValue("--amber"), [242, 183, 102]),
    isLight: document.documentElement.classList.contains("light"),
  };
}

function rgba([r, g, b]: [number, number, number], a: number): string {
  return `rgba(${r}, ${g}, ${b}, ${Math.max(0, Math.min(1, a)).toFixed(3)})`;
}

function buildLattice(count: number): { nodes: VecNode[]; edges: Edge[]; adjacency: number[][] } {
  const nodes: VecNode[] = [];
  const goldenAngle = Math.PI * (3 - Math.sqrt(5));

  for (let i = 0; i < count; i++) {
    const t = (i + 0.5) / count;
    const y = 1 - 2 * t;
    const ring = Math.sqrt(Math.max(0, 1 - y * y));
    const theta = goldenAngle * i;
    // Slight layered shell variation so the lattice feels volumetric rather than flat
    const radius = 0.86 + ((i * 37) % 11) * 0.028;
    const x = Math.cos(theta) * ring * radius;
    const z = Math.sin(theta) * ring * radius;
    const tone: VecNode["tone"] =
      i % 7 === 0 ? "amber" : i % 3 === 0 ? "violet" : "brand";
    nodes.push({
      x,
      y: y * radius,
      z,
      tone,
      size: tone === "amber" ? 2.5 : tone === "violet" ? 2.2 : 2.0,
      phase: (i * 0.71) % (Math.PI * 2),
    });
  }

  const edgeKeys = new Set<string>();
  const edges: Edge[] = [];
  const adjacency: number[][] = Array.from({ length: count }, () => []);
  const k = count > 40 ? 3 : 2;

  for (let i = 0; i < count; i++) {
    const distances: { j: number; d2: number }[] = [];
    for (let j = 0; j < count; j++) {
      if (i === j) continue;
      const dx = nodes[i].x - nodes[j].x;
      const dy = nodes[i].y - nodes[j].y;
      const dz = nodes[i].z - nodes[j].z;
      distances.push({ j, d2: dx * dx + dy * dy + dz * dz });
    }
    distances.sort((a, b) => a.d2 - b.d2);

    for (let n = 0; n < k && n < distances.length; n++) {
      const j = distances[n].j;
      const a = Math.min(i, j);
      const b = Math.max(i, j);
      const key = `${a}:${b}`;
      if (!edgeKeys.has(key)) {
        edgeKeys.add(key);
        edges.push({ a, b, tone: nodes[a].tone });
        adjacency[a].push(b);
        adjacency[b].push(a);
      }
    }
  }

  return { nodes, edges, adjacency };
}

function computeWaveDistances(adjacency: number[][], startIdx: number): number[] {
  const dist = new Array<number>(adjacency.length).fill(99);
  dist[startIdx] = 0;
  const queue: number[] = [startIdx];
  while (queue.length > 0) {
    const curr = queue.shift()!;
    const nextDist = dist[curr] + 1;
    for (const nbr of adjacency[curr]) {
      if (dist[nbr] > nextDist) {
        dist[nbr] = nextDist;
        queue.push(nbr);
      }
    }
  }
  return dist;
}

export function SpatialMemoryCore({
  pulseTrigger = 0,
  orbitRef,
  className = "",
}: SpatialMemoryCoreProps) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const pulseStateRef = useRef<{
    active: boolean;
    startedAt: number;
    originIdx: number;
    waveCount: number;
  }>({ active: false, startedAt: 0, originIdx: 0, waveCount: 0 });

  const nodeCountRef = useRef(72);

  useEffect(() => {
    if (pulseTrigger > 0 && pulseTrigger !== pulseStateRef.current.waveCount) {
      pulseStateRef.current = {
        active: true,
        startedAt: performance.now(),
        originIdx: (pulseTrigger * 13 + 7) % Math.max(1, nodeCountRef.current),
        waveCount: pulseTrigger,
      };
    }
  }, [pulseTrigger]);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const prefersReduced =
      window.matchMedia?.("(prefers-reduced-motion: reduce)").matches ?? false;
    const isMobile = window.matchMedia?.("(max-width: 767px)").matches ?? false;
    const nodeCount = isMobile ? 30 : 72;
    nodeCountRef.current = nodeCount;
    const { nodes, edges, adjacency } = buildLattice(nodeCount);

    let palette = readPalette();
    let width = 0;
    let height = 0;
    let dpr = 1;
    let rafId = 0;
    let isVisible = true;
    let isPageVisible = document.visibilityState !== "hidden";

    // Rotation + inertia state
    let rx = 0.24;
    let ry = -0.35;
    let vx = 0;
    let vy = 0;
    let pointerX = -9999;
    let pointerY = -9999;
    let pointerActive = false;

    let cachedWaveOrigin = -1;
    let waveDistances: number[] = [];

    const ensureWaveDistances = (origin: number) => {
      const idx = origin % nodes.length;
      if (idx !== cachedWaveOrigin) {
        cachedWaveOrigin = idx;
        waveDistances = computeWaveDistances(adjacency, idx);
      }
      return waveDistances;
    };

    const resize = () => {
      const parent = canvas.parentElement;
      if (!parent) return;
      const rect = parent.getBoundingClientRect();
      width = Math.max(1, rect.width);
      height = Math.max(1, rect.height);
      dpr = Math.min(window.devicePixelRatio || 1, 2);
      canvas.width = Math.round(width * dpr);
      canvas.height = Math.round(height * dpr);
      canvas.style.width = `${width}px`;
      canvas.style.height = `${height}px`;
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    };

    if (orbitRef) {
      orbitRef.current = {
        addImpulse: (dx: number, dy: number) => {
          if (prefersReduced) return;
          vy += dx * 0.00055;
          vx += dy * 0.00055;
        },
        setPointer: (x: number, y: number, active: boolean) => {
          pointerX = x;
          pointerY = y;
          pointerActive = active;
        },
      };
    }

    const drawFrame = (now: number) => {
      if (width <= 0 || height <= 0) return;
      ctx.clearRect(0, 0, width, height);

      // Anchor slightly right on desktop so the lattice frames the console preview naturally
      const centerX = width >= 1024 ? width * 0.68 : width * 0.52;
      const centerY = height * 0.5;
      const spherePx = Math.min(width * (width >= 1024 ? 0.34 : 0.44), height * 0.45, 340);
      const fov = 4.1;
      const camZ = 3.2;

      const cosY = Math.cos(ry);
      const sinY = Math.sin(ry);
      const cosX = Math.cos(rx);
      const sinX = Math.sin(rx);

      const projected: ProjectedNode[] = new Array(nodes.length);
      for (let i = 0; i < nodes.length; i++) {
        const n = nodes[i];
        // Rotate around Y then X
        const x1 = n.x * cosY - n.z * sinY;
        const z1 = n.x * sinY + n.z * cosY;
        const y2 = n.y * cosX - z1 * sinX;
        const z2 = n.y * sinX + z1 * cosX;

        const scale = fov / (fov + z2 + camZ);
        const sx = centerX + x1 * spherePx * scale * 1.45;
        const sy = centerY + y2 * spherePx * scale * 1.45;
        const depthAlpha = Math.max(0.14, Math.min(1, (z2 + 1.35) / 2.4));

        projected[i] = { sx, sy, z: z2, scale, depthAlpha, nodeIdx: i, node: n };
      }

      // Compute active retrieval beam wave state
      let pulseProgress = -1;
      let dists: number[] = [];
      if (pulseStateRef.current.active && !prefersReduced) {
        const elapsed = (now - pulseStateRef.current.startedAt) / 1150;
        if (elapsed >= 1) {
          pulseStateRef.current.active = false;
        } else {
          pulseProgress = elapsed;
          dists = ensureWaveDistances(pulseStateRef.current.originIdx);
        }
      }

      const alphaScale = palette.isLight ? 0.58 : 0.72;
      const ptrRadius = isMobile ? 90 : 140;

      // Draw edges first
      ctx.lineCap = "round";
      for (let i = 0; i < edges.length; i++) {
        const e = edges[i];
        const pa = projected[e.a];
        const pb = projected[e.b];
        const baseColor = palette[e.tone];

        let alpha = ((pa.depthAlpha + pb.depthAlpha) * 0.5) * 0.24 * alphaScale;
        let lineWidth = 0.85;
        let strokeRgb = baseColor;

        // Pointer proximity highlight
        if (pointerActive && !prefersReduced) {
          const mx = (pa.sx + pb.sx) * 0.5;
          const my = (pa.sy + pb.sy) * 0.5;
          const d = Math.hypot(mx - pointerX, my - pointerY);
          if (d < ptrRadius) {
            const boost = 1 - d / ptrRadius;
            alpha += boost * 0.42 * alphaScale;
            lineWidth += boost * 0.9;
            strokeRgb = palette.brand;
          }
        }

        // Retrieval pulse wave across nearest-neighbor hops
        if (pulseProgress >= 0) {
          const hop = Math.min(dists[e.a] ?? 99, dists[e.b] ?? 99);
          const wavePos = pulseProgress * 5.2;
          const delta = Math.abs(hop - wavePos);
          if (delta < 1.15) {
            const glow = 1 - delta / 1.15;
            alpha += glow * 0.65 * (1 - pulseProgress * 0.35);
            lineWidth += glow * 1.4;
            strokeRgb = hop < 2 ? palette.amber : palette.brand;
          }
        }

        ctx.strokeStyle = rgba(strokeRgb, alpha);
        ctx.lineWidth = lineWidth;
        ctx.beginPath();
        ctx.moveTo(pa.sx, pa.sy);
        ctx.lineTo(pb.sx, pb.sy);
        ctx.stroke();
      }

      // Painter's sort nodes back-to-front (largest z is furthest away)
      const sorted = [...projected].sort((a, b) => b.z - a.z);
      const tSec = now * 0.001;

      for (let i = 0; i < sorted.length; i++) {
        const p = sorted[i];
        let color = palette[p.node.tone];
        let glowRadius = p.node.size * p.scale * 4.4;
        let coreRadius = p.node.size * p.scale * 1.3;
        const breathe = prefersReduced ? 1 : 0.88 + 0.12 * Math.sin(tSec * 1.4 + p.node.phase);
        let nodeAlpha = p.depthAlpha * 0.82 * breathe * (palette.isLight ? 0.72 : 1);

        if (pointerActive && !prefersReduced) {
          const d = Math.hypot(p.sx - pointerX, p.sy - pointerY);
          if (d < ptrRadius) {
            const boost = 1 - d / ptrRadius;
            nodeAlpha = Math.min(1, nodeAlpha + boost * 0.45);
            glowRadius += boost * 6;
            coreRadius += boost * 0.9;
          }
        }

        if (pulseProgress >= 0) {
          const hop = dists[p.nodeIdx] ?? 99;
          const wavePos = pulseProgress * 5.2;
          const delta = Math.abs(hop - wavePos);
          if (delta < 1.0) {
            const glow = 1 - delta;
            color = hop === 0 ? palette.amber : palette.brand;
            nodeAlpha = Math.min(1, nodeAlpha + glow * 0.65);
            glowRadius += glow * 10;
            coreRadius += glow * 1.6;
          }
        }

        // Soft radial node halo
        const grad = ctx.createRadialGradient(p.sx, p.sy, 0, p.sx, p.sy, glowRadius);
        grad.addColorStop(0, rgba(color, nodeAlpha * 0.55));
        grad.addColorStop(1, rgba(color, 0));
        ctx.fillStyle = grad;
        ctx.beginPath();
        ctx.arc(p.sx, p.sy, glowRadius, 0, Math.PI * 2);
        ctx.fill();

        // Crisp node core
        ctx.fillStyle = rgba(color, Math.min(1, nodeAlpha + 0.15));
        ctx.beginPath();
        ctx.arc(p.sx, p.sy, coreRadius, 0, Math.PI * 2);
        ctx.fill();
      }
    };

    const tick = (now: number) => {
      if (!isVisible || !isPageVisible || prefersReduced) {
        rafId = 0;
        return;
      }

      // Gentle auto-rotation + damped pointer inertia
      ry += 0.0022 + vy;
      rx += vx;
      rx = Math.max(-0.85, Math.min(0.85, rx));
      vx *= 0.94;
      vy *= 0.94;

      drawFrame(now);
      rafId = window.requestAnimationFrame(tick);
    };

    const startLoop = () => {
      if (prefersReduced || rafId !== 0 || !isVisible || !isPageVisible) return;
      rafId = window.requestAnimationFrame(tick);
    };

    resize();
    drawFrame(performance.now());
    startLoop();

    const resizeObserver = new ResizeObserver(() => {
      resize();
      if (prefersReduced || !rafId) {
        drawFrame(performance.now());
      }
    });
    if (canvas.parentElement) {
      resizeObserver.observe(canvas.parentElement);
    }

    const intersectionObserver = new IntersectionObserver(
      (entries) => {
        isVisible = entries.some((entry) => entry.isIntersecting);
        if (isVisible && !prefersReduced) {
          startLoop();
        } else if (!isVisible && rafId !== 0) {
          window.cancelAnimationFrame(rafId);
          rafId = 0;
        }
      },
      { threshold: 0.01 },
    );
    intersectionObserver.observe(canvas);

    const onVisibilityChange = () => {
      isPageVisible = document.visibilityState !== "hidden";
      if (isPageVisible && isVisible && !prefersReduced) {
        startLoop();
      } else if (!isPageVisible && rafId !== 0) {
        window.cancelAnimationFrame(rafId);
        rafId = 0;
      }
    };
    document.addEventListener("visibilitychange", onVisibilityChange);

    // Re-sync palette if user toggles dark/light mode
    const themeObserver = new MutationObserver(() => {
      palette = readPalette();
      if (prefersReduced || !rafId) {
        drawFrame(performance.now());
      }
    });
    themeObserver.observe(document.documentElement, {
      attributes: true,
      attributeFilter: ["class"],
    });

    return () => {
      if (rafId !== 0) window.cancelAnimationFrame(rafId);
      resizeObserver.disconnect();
      intersectionObserver.disconnect();
      themeObserver.disconnect();
      document.removeEventListener("visibilitychange", onVisibilityChange);
      if (orbitRef) orbitRef.current = null;
    };
  }, [orbitRef]);

  return (
    <canvas
      ref={canvasRef}
      aria-hidden="true"
      className={`pointer-events-none block h-full w-full ${className}`}
    />
  );
}
