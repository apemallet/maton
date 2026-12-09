"""Summarize the core v4 checkpoints on the original No Man's Land course."""

import argparse
import json
import os
from pathlib import Path

import numpy as np

from maton.rendering import trace_episode


METHODS = {"ppo": "PPO", "sac": "SAC", "dreamer": "DreamerV3", "tdmpc2": "TD-MPC2"}
FAR_EDGE = 4.55
MIN_UPRIGHT_HEIGHT = 0.5  # half the v4 biped's 1 m spawn height


def upright_past_pit(episode: Path) -> bool:
    trace = trace_episode(episode, digits=8)
    torso_x, torso_z, pitch = np.asarray(trace["frames"])[:, :3].T
    left, right, _, top = np.asarray(trace["terrain"]).T
    inside = (torso_x[:, None] >= left) & (torso_x[:, None] <= right)
    floor = np.max(np.where(inside, top, -np.inf), axis=1)
    floor = np.where(np.isfinite(floor), floor, 0.0)
    upright = (torso_z - floor >= MIN_UPRIGHT_HEIGHT) & (np.cos(pitch) >= np.cos(1.4))
    return bool(np.any((torso_x >= FAR_EDGE) & upright))


def build_report(output: Path, evaluations: list[Path], videos: list[Path]) -> None:
    def link(label: str, path: Path) -> str:
        return f"[{label}]({Path(os.path.relpath(path, output.parent)).as_posix()})"

    lines = [
        "# NML v1 zero-shot",
        "",
        "Final v4 seed-0 checkpoints, evaluated locally on CPU. Each method ran 10 matched",
        "terrain seeds (1000–1009) on the 8.25 m NML v1 level-1 course with a 0.85 m pit,",
        "nominal physics, and a 40.96 s time limit. TD-MPC2 used its planner.",
        "",
        "| Method | Course finishes | Upright past the pit | Mean final distance | Trial data | Replay |",
        "| --- | ---: | ---: | ---: | --- | --- |",
    ]
    for label, evaluation in zip(METHODS.values(), evaluations, strict=True):
        summary_path = evaluation / "summary.json"
        summary = json.loads(summary_path.read_text())
        crossed = [
            result["seed"]
            for index, result in enumerate(summary["results"])
            if upright_past_pit(evaluation / f"episode-{index:04d}")
        ]
        count = summary["episodes"]
        crossings = f"{len(crossed)}/{count}"
        if crossed:
            crossings += " (seed " + ", ".join(map(str, crossed)) + ")"
        render_dir = evaluation.parents[1] / "render"
        replays = [link(video.stem.removeprefix("nml-v1-"), video) for video in videos
                   if video.parent == render_dir]
        lines.append(f"| {label} | {summary['successes']}/{count} | {crossings} | "
                     f"{summary['mean_distance']:.2f} m | {link('Summary', summary_path)} | "
                     f"{', '.join(replays)} |")
    lines += ["", "A pit exit counts when the torso reaches the far edge at 4.55 m with the",
              "environment's upright height and pitch thresholds satisfied. Course finishes",
              "use the environment's success flag.", ""]
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(lines))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--evaluations", type=Path, nargs=len(METHODS), required=True)
    parser.add_argument("--videos", type=Path, nargs="*", default=[])
    args = parser.parse_args()
    build_report(args.output, args.evaluations, args.videos)
