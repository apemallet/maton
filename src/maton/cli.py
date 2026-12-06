"""Training and retrospective episode inspection."""

import argparse
import json
from pathlib import Path

from maton.algorithms import algorithm as lookup, use_evaluation_platform
from maton.config import load_run, save_run
from maton.jobs import Job
from maton.sessions import Pause, resuming
from maton.training import TrainingConfig


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Planar MJX obstacle walker")
    commands = parser.add_subparsers(dest="command", required=True)
    train = commands.add_parser("train", help="Train the job's algorithm")
    train.add_argument("--config", type=Path, required=True)
    train.add_argument("--seed", type=int, help="Select a training seed from the job config")
    train.add_argument("--output", type=Path, required=True,
                       help="New run directory, or an existing one with matching settings to resume")
    train.add_argument("--hours", type=float, help="Pause after this much wall-clock time")
    train.add_argument("--steps", type=int, help="Pause once this many total transitions are reached")
    rollout = commands.add_parser("rollout", help="Evaluate a saved checkpoint on fresh courses")
    rollout.add_argument("run", type=Path)
    rollout.add_argument("--checkpoint", type=Path)
    rollout.add_argument("--output", type=Path, required=True)
    rollout.add_argument("--seed", type=int, default=1000)
    rollout.add_argument("--episodes", type=int, default=1)
    rollout.add_argument("--level", type=int, help="Curriculum level (1-based); default: checkpoint's level")
    render = commands.add_parser("render", help="Render a saved episode to MP4")
    render.add_argument("episode", type=Path)
    render.add_argument("--output", type=Path)
    preview = commands.add_parser("view-walker", help="Save a labeled PNG preview of a walker TOML")
    preview.add_argument("walker", type=Path)
    preview.add_argument("--output", type=Path, help="PNG path; default: data/walkers/<walker-name>.png")
    preview.add_argument("--neutral", action="store_true", help="Pose motor joints at their neutral targets")
    args = parser.parse_args(argv)

    if args.command == "train":
        job = Job.load(args.config, seed=args.seed)
        config = job.config()
        checkpoint = job.initial_checkpoint()
        if checkpoint is not None and not resuming(args.output) and not checkpoint.is_file():
            parser.error(f"Checkpoint does not exist: {checkpoint}; build the source job with Snakemake first")
        env = config.environment()
        if (args.output / "run.json").exists():
            saved, current = load_run(args.output).resolved(), config.resolved()
            if saved["algorithm"] == config.algorithm:
                saved_trainer, current_trainer = saved[config.algorithm], current[config.algorithm]
                if saved_trainer.get("multi_device") is False and current_trainer.get("multi_device") is None:
                    # Older Dreamer and TD-MPC2 runs recorded the old default as False.
                    saved_trainer["multi_device"] = None
            if saved != current:
                parser.error(f"{args.output} was trained with different settings; use a new output")
        else:
            save_run(config, args.output)
        trainer = lookup(config.algorithm).load()
        pause = Pause(args.hours, args.steps)
        with pause.catching_interrupt():
            result = trainer.train(env, config.trainer_config(), TrainingConfig(**config.training),
                                   args.output, config.seed, pause=pause, checkpoint=checkpoint)
        print(json.dumps(result, indent=2))
    elif args.command == "rollout":
        from maton.replay import evaluate
        config = load_run(args.run)
        if args.episodes < 1:
            parser.error("--episodes must be positive")
        use_evaluation_platform(config.algorithm)  # match Snakemake evaluations
        spec = lookup(config.algorithm)
        agent = spec.load().load_agent(args.checkpoint or spec.checkpoint(args.run))
        env = config.environment()
        level = args.level - 1 if args.level is not None else agent.curriculum_level
        if not 0 <= level < len(env.curriculum.levels):
            parser.error("--level is outside this curriculum")
        print(json.dumps(evaluate(env, agent, args.output, args.seed, args.episodes, level), indent=2))
    elif args.command == "view-walker":
        from maton.preview import preview_walker
        print(preview_walker(args.walker, args.output, neutral=args.neutral))
    else:
        from maton.rendering import render_episode
        print(render_episode(args.episode, args.output))
