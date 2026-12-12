import type { Box, Course, Index, Run, Trace } from './types';

export const ALGORITHMS: Record<string, string> = {
  dreamer: 'DreamerV3',
  tdmpc2: 'TD-MPC2',
  sac: 'SAC',
  ppo: 'PPO'
};

export const duration = (trace: Trace) => (trace.frames.length - 1) * trace.dt;

/** The frame at `time` seconds, interpolated; holds the first and last frames. */
export function sample(trace: Trace, time: number): number[] {
  return sampleFrames(trace.frames, time / trace.dt);
}

export function sampleFrames(frames: number[][], frame: number): number[] {
  const last = frames.length - 1;
  const f = Math.max(0, Math.min(last, frame));
  const i = Math.floor(f);
  const a = frames[i];
  const b = frames[Math.min(i + 1, last)];
  return a.map((v, k) => v + (b[k] - v) * (f - i));
}

/** Same slab test as `rendering.eye_rays`: distance to the nearest box, capped at `reach`. */
export function castRay(terrain: Box[], x: number, z: number, angle: number, reach: number): number {
  const dx = Math.cos(angle) || 1e-6;
  const dz = Math.sin(angle) || 1e-6;
  let best = reach;
  for (const [x0, x1, z0, z1] of terrain) {
    const tx1 = (x0 - x) / dx, tx2 = (x1 - x) / dx;
    const tz1 = (z0 - z) / dz, tz2 = (z1 - z) / dz;
    const near = Math.max(Math.min(tx1, tx2), Math.min(tz1, tz2), 0);
    const far = Math.min(Math.max(tx1, tx2), Math.max(tz1, tz2));
    if (far >= near) best = Math.min(best, near);
  }
  return best;
}

/** World angles of the lidar rays. They tilt with the torso unless the policy's are world-fixed. */
export function lidarAngles(lidar: Trace['lidar'], pitch: number): number[] {
  const span = Math.PI / 2 + Math.PI / (lidar.world_frame ? 6 : 12);
  const tilt = lidar.world_frame ? 0 : pitch;
  return Array.from(
    { length: lidar.count },
    (_, i) => -Math.PI / 2 + (i / Math.max(1, lidar.count - 1)) * span - tilt
  );
}

/** Boxes with open air beneath them (head-hitters): some lower box under the same x ends 5+ cm below. */
export function overheadBoxes(terrain: Box[]): Set<Box> {
  return new Set(
    terrain.filter(([x0, x1, z0]) =>
      terrain.some(([a0, a1, , b1]) => a0 < x1 && a1 > x0 && b1 < z0 - 0.05)
    )
  );
}

/** Left edge of a `view`-metre window that follows the torso without leaving the course.
 *  Averaged over nearby frames, so it is smooth and the same however you scrub there. */
export function cameraLeft(trace: Trace, time: number, view: number, anchor = 0.35): number {
  let x = 0;
  for (let i = -5; i <= 5; i++) x += sample(trace, time + i * 0.05)[0] / 11;
  const left = Math.min(...trace.terrain.map((b) => b[0]));
  const right = Math.max(...trace.terrain.map((b) => b[1]));
  if (right - left <= view) return (left + right - view) / 2;
  return Math.max(left, Math.min(right - view, x - view * anchor));
}

const order = (algorithm: string) => Object.keys(ALGORITHMS).indexOf(algorithm);

/** A course's runs in a stable order: by learner, then name. */
export function courseRuns(course: Course, runs: Run[]): Run[] {
  const ids = new Set(course.replays.map((r) => r.run));
  return runs
    .filter((run) => ids.has(run.id))
    .sort((a, b) => order(a.algorithm) - order(b.algorithm) || a.id.localeCompare(b.id));
}

/** One run per learner: the shortest name, which is the plain baseline rather than a variant. */
export function defaultRuns(course: Course, runs: Run[]): string[] {
  const best = new Map<string, string>();
  for (const run of courseRuns(course, runs)) {
    const held = best.get(run.algorithm);
    if (!held || run.id.length < held.length) best.set(run.algorithm, run.id);
  }
  return [...best.values()];
}

/** The most telling course to open on: most learners, then the most mixed outcomes. */
export function defaultCourse(courses: Course[], runs: Run[]): Course {
  const score = (course: Course) => {
    const wins = course.replays.filter((r) => r.success).length;
    return defaultRuns(course, runs).length * 100 + Math.min(wins, course.replays.length - wins);
  };
  return courses.reduce((best, course) => (score(course) > score(best) ? course : best));
}

const sentence = (slug: string) =>
  slug.replace(/-/g, ' ').replace(/\bnml\b/g, 'NML').replace(/^./, (c) => c.toUpperCase());

export type Category = 'ladder' | 'unseen' | 'gallery';
export const CATEGORIES: Record<Category, string> = {
  ladder: 'Training ladder',
  unseen: 'Never seen before',
  gallery: 'Obstacle gallery'
};

export function category(course: Course): Category {
  if (course.evaluation.startsWith('level-')) return 'ladder';
  return /^(ood|nml)-/.test(course.evaluation) ? 'unseen' : 'gallery';
}

/** "Dangerous gaps" for a ladder level; otherwise the evaluation's own name. */
export function courseName(course: Course): string {
  if (category(course) === 'ladder') return sentence(course.level ?? course.evaluation);
  return sentence(course.evaluation.replace(/^ood-/, ''));
}

export function courseTag(course: Course): string {
  const level = course.evaluation.match(/^level-(\d+)$/)?.[1];
  const kind = level ? `Level ${level}` : sentence(course.level ?? '');
  return [kind === courseName(course) ? '' : kind, `seed ${course.seed}`].filter(Boolean).join(' · ');
}

/** The longest successful runs, one per evaluation: what the front page shows off. */
export function highlights(index: Index, count = 6) {
  const seen = new Set<string>();
  return index.courses
    .flatMap((course) => course.replays.filter((r) => r.success).map((replay) => ({ course, replay })))
    .sort((a, b) => b.replay.distance - a.replay.distance)
    .filter(({ course }) => !seen.has(course.evaluation) && seen.add(course.evaluation))
    .slice(0, count)
    .map((h) => ({ ...h, run: index.runs.find((r) => r.id === h.replay.run)! }));
}

/** Courses where at least three learners compete, and the runs that appear on three or more. */
export function scoreboard(index: Index): { courses: Course[]; runs: Run[] } {
  const courses = index.courses.filter((c) => defaultRuns(c, index.runs).length >= 3);
  const replays = courses.flatMap((c) => c.replays);
  const runs = courseRuns({ replays } as Course, index.runs).filter(
    (run) => replays.filter((r) => r.run === run.id).length >= 3
  );
  return { courses, runs };
}
