import { readFileSync } from 'node:fs';
import { describe, expect, it } from 'vitest';
import { cameraLeft, castRay, courseRuns, defaultCourse, defaultRuns, duration, highlights, lidarAngles, overheadBoxes, sample, scoreboard } from './replay';
import type { Box, Index, Trace } from './types';

const floor: Box = [-2, 20, -1, 0];
const trace: Trace = {
  dt: 0.5,
  lidar: { count: 3, range: 3 },
  terrain: [floor],
  geoms: [],
  frames: [[0, 1, 0], [2, 1, 0], [4, 1, 0]]
};

describe('playback', () => {
  it('interpolates between frames and holds both ends', () => {
    expect(duration(trace)).toBe(1);
    expect(sample(trace, 0.25)[0]).toBe(1);
    expect(sample(trace, -1)[0]).toBe(0);
    expect(sample(trace, 9)[0]).toBe(4);
  });

  it('keeps the camera on the course', () => {
    expect(cameraLeft(trace, 0, 4)).toBeGreaterThanOrEqual(-2);
    expect(cameraLeft(trace, 1, 30)).toBe(-6); // wider than the course: centred
  });
});

describe('lidar', () => {
  it('measures to the nearest box, up to its range', () => {
    expect(castRay([floor], 0, 1, -Math.PI / 2, 3)).toBeCloseTo(1);
    expect(castRay([floor], 0, 1, Math.PI / 2, 3)).toBe(3);
  });

  it('tilts with the torso unless world-fixed', () => {
    expect(lidarAngles(trace.lidar, 0.5)[0]).toBeCloseTo(-Math.PI / 2 - 0.5);
    expect(lidarAngles({ ...trace.lidar, world_frame: true }, 0.5)[0]).toBeCloseTo(-Math.PI / 2);
  });
});

it('treats only boxes with air beneath as overhead', () => {
  const slab: Box = [1, 2, 1.2, 1.5];
  expect([...overheadBoxes([floor, slab])]).toEqual([slab]);
});

// The real data, so a change to src/maton/web.py that breaks the page fails here.
describe('published data', () => {
  const read = (file: string) => JSON.parse(readFileSync(new URL(`../../../data/web/${file}`, import.meta.url), 'utf8'));
  const index: Index = read('index.json');

  it('opens on a course comparing one run per learner', () => {
    const course = defaultCourse(index.courses, index.runs);
    const chosen = defaultRuns(course, index.runs);
    expect(chosen.length).toBeGreaterThan(1);
    const learners = courseRuns(course, index.runs).filter((r) => chosen.includes(r.id)).map((r) => r.algorithm);
    expect(new Set(learners).size).toBe(chosen.length);
  });

  it('scores only runs with enough courses to compare', () => {
    const board = scoreboard(index);
    expect(board.courses.length).toBeGreaterThan(2);
    for (const run of board.runs) {
      const entered = board.courses.filter((c) => c.replays.some((r) => r.run === run.id));
      expect(entered.length, run.id).toBeGreaterThanOrEqual(3);
    }
  });

  it('shows off only successful runs, one per evaluation', () => {
    const reel = highlights(index);
    expect(reel.length).toBeGreaterThan(0);
    expect(reel.every((h) => h.replay.success && h.run)).toBe(true);
    expect(new Set(reel.map((h) => h.course.evaluation)).size).toBe(reel.length);
  });

  it('has a well-formed trace behind every replay', () => {
    for (const course of index.courses) {
      for (const replay of course.replays) {
        const t: Trace = read(replay.file);
        const width = 3 + 2 * t.geoms.reduce((n, g) => n + g.points, 0);
        expect(t.frames.every((f) => f.length === width), replay.file).toBe(true);
      }
    }
  });
});
