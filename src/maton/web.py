"""Replay data for the web viewer (`web/`): a trace per rendered episode, plus an index.

Built only from rollouts already on disk, so it never triggers training or evaluation.
"""

import argparse
from collections.abc import Iterator
import hashlib
import json
from pathlib import Path
from typing import Any

from maton.jobs import Job

CONFIGS, RUNS = Path("configs/jobs"), Path("data/jobs")
EPISODE_FILES = ("episode.json", "model.xml", "trajectory.npz")
LFS_POINTER = b"version https://git-lfs"


def saved_episodes(configs: Path = CONFIGS, runs: Path = RUNS) -> Iterator[tuple[Job, str, Path]]:
    """Each `(run, evaluation, episode folder)` that a job renders (`render = [...]`) and that
    has been recorded here. Smoke jobs are plumbing checks, not results."""
    for path in sorted(configs.rglob("*.toml")):
        if path.stem.startswith("smoke"):
            continue
        for job in Job.runs(path):
            stage = "zero-shot" if job.name.startswith("zero-shot/") else "eval"
            for name, evaluation in job.evaluations.items():
                for index in evaluation.render:
                    episode = runs / job.name / stage / name / f"episode-{index:04d}"
                    if all((episode / file).is_file() for file in EPISODE_FILES):
                        yield job, name, episode


def sources(configs: Path = CONFIGS, runs: Path = RUNS) -> list[Path]:
    """Every file the replay data is built from."""
    found: dict[Path, None] = {}
    for job, _, episode in saved_episodes(configs, runs):
        optional = (episode.parent / "summary.json", runs / job.name / "progress" / "progress.json")
        for path in (*(episode / file for file in EPISODE_FILES), *(p for p in optional if p.is_file())):
            found[path] = None
    return list(found)


def _read(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def _write(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, separators=(",", ":")) + "\n", encoding="utf-8", newline="\n")


def build(output: Path, configs: Path = CONFIGS, runs: Path = RUNS) -> dict[str, Any]:
    """Write `index.json` and `traces/<run>/<evaluation>-seed<N>.json` under `output`.

    The index lists `runs` (with their scores per evaluation) and `courses`. A course is one
    terrain under one set of physics, so its replays can be compared side by side.
    """
    from maton.rendering import trace_episode
    from maton.terrain import BEYOND_FINISH

    index: dict[str, dict[str, Any]] = {}
    courses: dict[str, dict[str, Any]] = {}
    for job, name, episode in saved_episodes(configs, runs):
        with (episode / "trajectory.npz").open("rb") as file:
            if file.read(len(LFS_POINTER)) == LFS_POINTER:
                raise RuntimeError(f"{episode}/trajectory.npz is a Git LFS pointer; run git lfs pull")
        if job.name not in index:
            progress = _read(runs / job.name / "progress" / "progress.json")
            index[job.name] = dict(id=job.name, algorithm=job.algorithm, seed=job.seed,
                                   steps=progress.get("steps"), hours=progress.get("hours"), evaluations={})
        if name not in index[job.name]["evaluations"]:
            summary = _read(episode.parent / "summary.json")
            index[job.name]["evaluations"][name] = dict(successRate=summary.get("success_rate"),
                                                        meanDistance=summary.get("mean_distance"),
                                                        episodes=summary.get("episodes"))
        trace = trace_episode(episode, digits=3)
        metadata = _read(episode / "episode.json")
        seed, physics = metadata["seed"], metadata.get("physics", {})
        file = f"traces/{job.name}/{name}-seed{seed}.json"
        _write(output / file, trace)
        shape = json.dumps([trace["terrain"], physics], sort_keys=True).encode()
        key = f"{name}-seed{seed}-{hashlib.sha256(shape).hexdigest()[:6]}"
        course = courses.setdefault(key, dict(
            id=key, evaluation=name, level=metadata.get("level_name"), seed=seed,
            # Only what differs from nominal physics.
            physics={k: round(v, 2) for k, v in physics.items() if abs(v - 1) > 0.005},
            # Every course keeps this much floor past its finish line.
            finish=round(max(box[1] for box in trace["terrain"]) - BEYOND_FINISH, 3),
            terrain=trace["terrain"], replays=[]))  # terrain: for the course picker's silhouettes
        course["replays"].append(dict(
            run=job.name, success=metadata["success"], distance=round(metadata["distance"], 2),
            seconds=round(metadata["steps"] * metadata["dt"], 2), file=file))
    if not index:
        raise ValueError(f"No recorded episodes under {runs}; build a job's evaluations first")
    ordered = sorted(courses.values(),
                     key=lambda c: (not c["evaluation"].startswith("level-"), c["evaluation"], c["seed"], c["id"]))
    result = {"runs": list(index.values()), "courses": ordered}
    _write(output / "index.json", result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    result = build(parser.parse_args().output)
    replays = sum(len(course["replays"]) for course in result["courses"])
    print(f"{replays} replays of {len(result['courses'])} courses from {len(result['runs'])} runs")


if __name__ == "__main__":
    main()
