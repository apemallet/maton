// The backdrop behind a course: sky, sun (or moon and stars), drifting clouds, parallax mesas.
import type { Palette } from './draw';
import { rng } from './random';

interface Backdrop {
  width: number;
  height: number;
  /** Camera position in pixels; layers scroll at a fraction of it. */
  scroll: number;
  /** Screen y of ground level. */
  horizon: number;
  /** Seconds, for clouds. */
  clock: number;
  night: boolean;
  colors: Palette;
}

const TILE = 1600;

/** Flat-topped, stepped silhouettes that repeat every TILE pixels. */
function mesas(seed: number) {
  const random = rng(seed);
  const blocks: [number, number][] = [];
  for (let x = 0; x < TILE; ) {
    const width = Math.min(TILE - x, 50 + random() * 170);
    const tall = random() > 0.55 ? 0.35 + random() * 0.65 : random() * 0.3;
    blocks.push([width, tall]);
    x += width;
  }
  return blocks;
}

const LAYERS = [
  { blocks: mesas(11), color: 'hill-1', parallax: 0.08, rise: 0.46 },
  { blocks: mesas(29), color: 'hill-2', parallax: 0.18, rise: 0.31 },
  { blocks: mesas(47), color: 'hill-3', parallax: 0.34, rise: 0.17 }
] as const;

export function drawBackdrop(ctx: CanvasRenderingContext2D, scene: Backdrop) {
  const { width: w, height: h, scroll, horizon, clock, night, colors: c } = scene;

  const sky = ctx.createLinearGradient(0, 0, 0, horizon);
  sky.addColorStop(0, c.sky);
  sky.addColorStop(1, c.bg);
  ctx.fillStyle = sky;
  ctx.fillRect(0, 0, w, h);

  if (night) {
    const random = rng(5);
    ctx.fillStyle = c.sun;
    for (let i = 0; i < w / 14; i++) {
      const x = random() * w, y = random() * horizon * 0.75, size = random() < 0.9 ? 1 : 2;
      ctx.globalAlpha = 0.25 + 0.45 * Math.abs(Math.sin(clock * (0.4 + random()) + i));
      ctx.fillRect(x, y, size, size);
    }
    ctx.globalAlpha = 1;
  }

  // Sun with two soft rings.
  const sx = w * 0.8, sy = h * 0.24, r = Math.min(h * 0.11, 64);
  ctx.fillStyle = c.sun;
  for (const [scale, alpha] of [[2.1, 0.07], [1.5, 0.12], [1, night ? 0.85 : 0.9]]) {
    ctx.globalAlpha = alpha;
    ctx.beginPath();
    ctx.arc(sx, sy, r * scale, 0, 2 * Math.PI);
    ctx.fill();
  }
  ctx.globalAlpha = 1;

  // Clouds: stacked flat bars, drifting.
  const random = rng(91);
  ctx.fillStyle = c.cloud;
  for (let i = 0; i < 5; i++) {
    const size = 50 + random() * 90, y = h * (0.08 + random() * 0.28), speed = 4 + random() * 8;
    const span = w + size * 3;
    const x = ((((random() * span + clock * speed - scroll * 0.04) % span) + span) % span) - size * 1.5;
    ctx.globalAlpha = 0.75;
    ctx.fillRect(x, y, size, 7);
    ctx.fillRect(x + size * 0.18, y - 7, size * 0.5, 7);
    ctx.fillRect(x + size * 0.4, y + 7, size * 0.8, 7);
  }
  ctx.globalAlpha = 1;

  for (const layer of LAYERS) {
    ctx.fillStyle = c[layer.color];
    const offset = -(((scroll * layer.parallax) % TILE) + TILE) % TILE;
    for (let start = offset; start < w; start += TILE) {
      let x = start;
      for (const [width, tall] of layer.blocks) {
        const top = horizon - h * (0.04 + layer.rise * tall);
        if (x + width > 0 && x < w) ctx.fillRect(Math.floor(x), top, Math.ceil(width) + 1, h - top);
        x += width;
      }
    }
  }
}
