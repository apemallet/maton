// Mirrors data/web, written by src/maton/web.py.
export interface Score {
  successRate: number | null;
  meanDistance: number | null;
  episodes: number | null;
}

export interface Run {
  id: string;
  algorithm: string;
  seed: number;
  steps: number | null;
  hours: number | null;
  evaluations: Record<string, Score>;
}

export interface CourseReplay {
  run: string;
  success: boolean;
  distance: number;
  seconds: number;
  file: string;
}

/** One terrain under one set of physics; its replays are directly comparable. */
export interface Course {
  id: string;
  evaluation: string;
  level: string | null;
  seed: number;
  physics: Record<string, number>;
  finish: number;
  terrain: Box[];
  replays: CourseReplay[];
}

export interface Index {
  runs: Run[];
  courses: Course[];
}

/** [x0, x1, z0, z1] in metres. */
export type Box = [number, number, number, number];

export interface Trace {
  dt: number;
  lidar: { count: number; range: number; world_frame?: boolean };
  terrain: Box[];
  geoms: { radius: number; points: number; depth: number }[];
  /** [torso x, torso z, pitch, ...x,z of every geom point] */
  frames: number[][];
  /** World-space face polylines. Paths gives the point count of each stroke. */
  face?: { paths: number[]; frames: number[][] };
}
