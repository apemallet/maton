// Canvas rendering of one moment of a replay, grown from the talk deck's renderer.
import { rng } from './random';
import { cameraLeft, castRay, duration, lidarAngles, overheadBoxes, sample, sampleFrames } from './replay';
import { drawBackdrop } from './scenery';
import type { Box, Trace } from './types';

const TOKENS = [
  'bg', 'line', 'rock', 'strata', 'terrain', 'lidar', 'walker', 'walker-near', 'walker-far',
  'accent', 'sky', 'sun', 'hill-1', 'hill-2', 'hill-3', 'cloud'
] as const;
export type Palette = Record<(typeof TOKENS)[number], string>;

export function readPalette(): Palette {
  const style = getComputedStyle(document.documentElement);
  return Object.fromEntries(TOKENS.map((t) => [t, style.getPropertyValue(`--${t}`).trim()])) as Palette;
}

export interface Scene {
  trace: Trace;
  time: number;
  width: number;
  height: number;
  finish: number;
  success: boolean;
  lidar: boolean;
  trails: boolean;
  night: boolean;
  colors: Palette;
  /** Seconds of wall time, for things that move while paused (flag, clouds). */
  clock: number;
  /** Where the walker sits across the view (0 left, 1 right). */
  anchor?: number;
  /** Where ground level sits down the view (0 top, 1 bottom). */
  baseline?: number;
  /** Metres of height shown. */
  metres?: number;
}

const overheadCache = new WeakMap<Trace, Set<Box>>();

export function drawScene(ctx: CanvasRenderingContext2D, scene: Scene) {
  const { trace, time, width: w, height: h, colors: c } = scene;
  // Never less than 3.5 m wide, so a phone still sees what's coming.
  const ppm = Math.min(h / (scene.metres ?? 2.35), w / 3.5);
  const view = w / ppm;
  const cam = cameraLeft(trace, time, view, scene.anchor);
  const horizon = h * (scene.baseline ?? 0.74);
  const X = (x: number) => (x - cam) * ppm;
  const Y = (z: number) => horizon - z * ppm;
  const state = sample(trace, time);
  const [tx, tz, pitch] = state;

  ctx.clearRect(0, 0, w, h);
  drawBackdrop(ctx, { width: w, height: h, scroll: cam * ppm, horizon, clock: scene.clock, night: scene.night, colors: c });

  // Terrain: stone columns with strata; overhead boxes hang as outlined slabs.
  let overhead = overheadCache.get(trace);
  if (!overhead) overheadCache.set(trace, (overhead = overheadBoxes(trace.terrain)));
  const visible = trace.terrain.filter((b) => b[1] > cam - 1 && b[0] < cam + view + 1);
  const ground = visible.filter((b) => !overhead.has(b));
  for (const box of visible) {
    const [x0, x1, z0, z1] = box;
    const y = Y(z1);
    const bottom = overhead.has(box) ? Y(z0) : h;
    if (y >= h) continue;
    ctx.fillStyle = c.rock;
    ctx.fillRect(X(x0), y, X(x1) - X(x0) + 0.5, bottom - y);
    ctx.save();
    ctx.beginPath();
    ctx.rect(X(x0), y, X(x1) - X(x0), bottom - y);
    ctx.clip();
    ctx.strokeStyle = c.strata;
    ctx.lineWidth = 1.2;
    const random = rng(Math.round(x0 * 1000) + 7);
    for (let d = 0.08 + 0.05 * random(); y + d * ppm < bottom; d += 0.1 + 0.12 * random()) {
      const tilt = (random() - 0.5) * 0.06 * ppm;
      ctx.beginPath();
      ctx.moveTo(X(x0), y + d * ppm - tilt);
      ctx.lineTo(X(x1), y + d * ppm + tilt);
      ctx.stroke();
    }
    ctx.beginPath();
    ctx.moveTo(X(x0), y);
    ctx.lineTo(X(x0), bottom);
    ctx.stroke();
    ctx.restore();
    if (overhead.has(box)) {
      ctx.strokeStyle = c.terrain;
      ctx.lineWidth = 2.2;
      ctx.strokeRect(X(x0), y, X(x1) - X(x0), bottom - y);
    }
  }

  // Skyline.
  const top = (x: number) => ground.reduce((g, b) => (x >= b[0] && x <= b[1] ? Math.max(g, b[3]) : g), -Infinity);
  const edges = [...new Set(ground.flatMap((b) => [b[0], b[1]]))].sort((a, b) => a - b);
  ctx.strokeStyle = c.terrain;
  ctx.lineWidth = 2.2;
  ctx.lineJoin = 'miter';
  ctx.beginPath();
  for (let i = 0, open = false; i + 1 < edges.length; i++) {
    const z = top((edges[i] + edges[i + 1]) / 2);
    if (!isFinite(z)) {
      if (open) ctx.lineTo(X(edges[i]), h + 2);
      open = false;
      continue;
    }
    const y = Math.min(Y(z), h + 2);
    if (!open) ctx.moveTo(X(edges[i]), h + 2);
    ctx.lineTo(X(edges[i]), y);
    ctx.lineTo(X(edges[i + 1]), y);
    open = true;
    if (i + 2 === edges.length) ctx.lineTo(X(edges[i + 1]), h + 2);
  }
  ctx.stroke();

  const after = time - duration(trace); // seconds since the episode ended
  const floor = top(scene.finish);
  if (isFinite(floor)) drawFlag(ctx, X(scene.finish), Y(floor), ppm, scene.clock, c);

  // Lidar as the policy sees it.
  if (scene.lidar) {
    ctx.strokeStyle = ctx.fillStyle = c.lidar;
    ctx.lineWidth = 1.1;
    for (const angle of lidarAngles(trace.lidar, pitch)) {
      const s = castRay(trace.terrain, tx, tz, angle, trace.lidar.range);
      const hit = s < trace.lidar.range;
      const x = tx + Math.cos(angle) * s, z = tz + Math.sin(angle) * s;
      ctx.globalAlpha = hit ? 0.75 : 0.3;
      ctx.beginPath();
      ctx.moveTo(X(tx), Y(tz));
      ctx.lineTo(X(x), Y(z));
      ctx.stroke();
      ctx.globalAlpha = 1;
      if (hit) ctx.fillRect(X(x) - 3, Y(z) - 3, 6, 6);
    }
  }

  // Ghosts of the last half second, then the walker itself.
  if (scene.trails) {
    for (let i = 4; i >= 1; i--) {
      const then = Math.min(time, duration(trace)) - i * 0.13;
      if (then < 0) continue;
      ctx.globalAlpha = 0.24 - i * 0.045;
      drawWalker(ctx, trace, sample(trace, then), X, Y, ppm, c, false);
    }
    ctx.globalAlpha = 1;
  }
  drawWalker(ctx, trace, state, X, Y, ppm, c, true);
  if (trace.face) {
    const points = sampleFrames(trace.face.frames, time / trace.dt);
    ctx.strokeStyle = '#fff1b8';
    ctx.lineWidth = 1.5;
    let k = 0;
    for (const length of trace.face.paths) {
      ctx.beginPath();
      ctx.moveTo(X(points[k]), Y(points[k + 1]));
      k += 2;
      for (let j = 1; j < length; j++, k += 2) ctx.lineTo(X(points[k]), Y(points[k + 1]));
      ctx.stroke();
    }
  }

  if (scene.success && after > 0 && isFinite(floor)) drawBurst(ctx, X(scene.finish), Y(floor + 0.65), ppm, after, c);
}

function drawWalker(
  ctx: CanvasRenderingContext2D,
  trace: Trace,
  state: number[],
  X: (x: number) => number,
  Y: (z: number) => number,
  ppm: number,
  c: Palette,
  inked: boolean
) {
  ctx.lineCap = 'round';
  ctx.lineJoin = 'round';
  let k = 3;
  for (const geom of trace.geoms) {
    const p: [number, number][] = [];
    for (let j = 0; j < geom.points; j++, k += 2) p.push([X(state[k]), Y(state[k + 1])]);
    const color = geom.depth > 0.01 ? c['walker-far'] : geom.depth < -0.01 ? c['walker-near'] : c.walker;
    const passes: [string, number][] = inked ? [[c.line, 3], [color, 0]] : [[color, 0]];
    for (const [paint, extra] of passes) {
      ctx.strokeStyle = ctx.fillStyle = paint;
      ctx.beginPath();
      if (p.length === 1) {
        ctx.arc(p[0][0], p[0][1], geom.radius * ppm + extra / 2, 0, 2 * Math.PI);
        ctx.fill();
        continue;
      }
      p.forEach(([x, y], j) => (j ? ctx.lineTo(x, y) : ctx.moveTo(x, y)));
      if (p.length === 2) {
        ctx.lineWidth = 2 * geom.radius * ppm + extra;
        ctx.stroke();
      } else {
        ctx.closePath();
        ctx.fill();
        if (extra) {
          ctx.lineWidth = extra;
          ctx.stroke();
        }
      }
    }
  }
}

/** A pennant that ripples. */
function drawFlag(ctx: CanvasRenderingContext2D, x: number, base: number, ppm: number, clock: number, c: Palette) {
  const pole = 0.8 * ppm, length = 0.38 * ppm, tall = 0.22 * ppm;
  const wave = (u: number) => Math.sin(clock * 6 - u * 5) * 0.035 * ppm * u;
  ctx.strokeStyle = c.line;
  ctx.lineWidth = 2.5;
  ctx.beginPath();
  ctx.moveTo(x, base);
  ctx.lineTo(x, base - pole);
  ctx.stroke();
  ctx.fillStyle = c.accent;
  ctx.beginPath();
  for (let i = 0; i <= 8; i++) {
    const u = i / 8;
    ctx.lineTo(x + u * length, base - pole + wave(u) + (u * tall) / 2);
  }
  for (let i = 8; i >= 0; i--) {
    const u = i / 8;
    ctx.lineTo(x + u * length, base - pole + wave(u) + tall - (u * tall) / 2);
  }
  ctx.closePath();
  ctx.fill();
}

/** Square confetti from the flag when a run finishes. A pure function of time, so it scrubs. */
function drawBurst(ctx: CanvasRenderingContext2D, x: number, y: number, ppm: number, age: number, c: Palette) {
  if (age > 1.5) return;
  const random = rng(1234);
  const paints = [c.accent, c.lidar, c.walker, c['walker-far'], c.line];
  for (let i = 0; i < 48; i++) {
    const angle = -Math.PI / 2 + (random() - 0.5) * 2.4, speed = (0.7 + random() * 1.5) * ppm;
    const px = x + Math.cos(angle) * speed * age;
    const py = y + Math.sin(angle) * speed * age + 1.4 * ppm * age * age;
    const size = 3 + random() * 5;
    ctx.save();
    ctx.globalAlpha = Math.max(0, 1 - age / 1.5);
    ctx.translate(px, py);
    ctx.rotate(age * (random() - 0.5) * 14);
    ctx.fillStyle = paints[i % paints.length];
    ctx.fillRect(-size / 2, -size / 2, size, size * 0.65);
    ctx.restore();
  }
}
