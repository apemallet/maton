"""Atomic artifact builders called by Snakemake."""

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import shutil
import subprocess
import tempfile
import time
from collections.abc import Iterator
from typing import Any

from dataclasses import asdict, replace

from maton.algorithms import use_evaluation_platform
from maton.config import Config
from maton.jobs import Evaluation, Job, fingerprint


@contextmanager
def staged_directory(output: Path) -> Iterator[Path]:
    """Publish only successful results; retries never see partial run directories."""
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f'.{output.name}-', dir=output.parent) as temporary:
        stage = Path(temporary) / 'artifact'
        yield stage
        if output.exists():
            raise FileExistsError(output)
        # Training summaries contain their checkpoint's path.
        summary = stage / 'summary.json'
        if summary.exists():
            # Match the JSON-escaped form: Windows separators are written as `\\`.
            escape = lambda path: json.dumps(str(path))[1:-1]
            summary.write_text(summary.read_text().replace(escape(stage), escape(output)))
        stage.rename(output)


def provenance(job: Job) -> dict:
    revision = subprocess.run(['git', 'rev-parse', 'HEAD'], capture_output=True, text=True)
    dirty = subprocess.run(['git', 'status', '--porcelain', '--untracked-files=normal'], capture_output=True, text=True)
    return dict(job=job.name, training_fingerprint=fingerprint(job.training_spec()),
                training=job.training_spec(), source_revision=revision.stdout.strip() or None,
                source_dirty=bool(dirty.stdout.strip()),
                source_fingerprint=fingerprint({str(p): hashlib.sha256(p.read_bytes()).hexdigest()
                                                for p in sorted(Path('src/maton').rglob('*.py'))}),
                lock_fingerprint=hashlib.sha256(Path('uv.lock').read_bytes()).hexdigest())


def progress_directory(job: Job) -> Path:
    """Resumable training for a job; shared between machines through Git LFS."""
    return Path('data/jobs') / job.name / 'progress'


def read_progress(job: Job) -> dict[str, Any] | None:
    path = progress_directory(job) / 'progress.json'
    return json.loads(path.read_text()) if path.exists() else None


def run_session(job: Job, hours: float | None = None, steps: int | None = None) -> dict:
    """Train `job` from its saved progress until done, `hours` elapse, `steps` is reached, or Ctrl-C."""
    import jax
    from maton.cli import main
    progress = progress_directory(job)
    signature = fingerprint(job.training_spec())
    log: dict[str, Any] = read_progress(job) or dict(job=job.name, algorithm=job.algorithm, training_fingerprint=signature,
                                     total=job.training_spec()['training'].get('steps', 256), steps=0,
                                     complete=False, hours=0.0, sessions=[])
    if log['training_fingerprint'] != signature:
        raise ValueError(f'{progress}: training settings changed since this progress began; '
                         'use a new job name or delete the progress directory')
    started, clock, before = datetime.now(timezone.utc), time.perf_counter(), log['steps']
    args = ['train', '--config', str(job.path), '--seed', str(job.seed), '--output', str(progress)]
    args += ['--hours', str(hours)] if hours is not None else []
    args += ['--steps', str(steps)] if steps is not None else []
    try:
        main(args)
    finally:
        summary_path = progress / 'summary.json'
        if summary_path.exists():
            summary = json.loads(summary_path.read_text())
            if summary['steps'] != before:
                revision = provenance(job)
                log['sessions'].append(dict(started=started.isoformat(timespec='seconds'),
                                            hours=round((time.perf_counter() - clock) / 3600, 4),
                                            steps=[before, summary['steps']], machine=platform.node(),
                                            device=jax.default_backend(), revision=revision['source_revision'],
                                            dirty=revision['source_dirty']))
            log.update(steps=summary['steps'], complete=summary['complete'],
                       hours=round(sum(session['hours'] for session in log['sessions']), 4),
                       curriculum=summary['curriculum'],
                       latest={key: value for key, value in (summary.get('last') or {}).items()
                               if key in ('episode_return', 'episode_return_mean', 'successes', 'steps')})
            (progress / 'progress.json').write_text(json.dumps(log, indent=2) + '\n')
    return log


def share(job: Job) -> None:
    """Commit the job's progress (weights through Git LFS) so another machine can resume it,
    plus any built evaluations and plots. Videos stay local; `eval/` rebuilds them."""
    git = lambda *args, **kw: subprocess.run(['git', *args], **kw)
    if git('config', '--get', 'filter.lfs.clean', capture_output=True).returncode != 0:
        raise SystemExit("Git LFS is not enabled here; run 'just install' first.")
    root = progress_directory(job).parent
    paths = [str(root / name) for name in ('progress', 'eval', 'curve', 'plots') if (root / name).exists()]
    git('add', *paths, check=True)
    git('commit', '-m', summary_line(status([job])[0]), '--', *paths, check=True)


def build_train(job: Job, output: Path) -> None:
    """Finish the job's progress (resuming any earlier sessions), then publish it."""
    progress = progress_directory(job)
    checkpoint = job.checkpoint(progress, Evaluation())
    log = read_progress(job)
    if (log is None or not log['complete'] or not checkpoint.is_file()
            or log['training_fingerprint'] != fingerprint(job.training_spec())):
        log = run_session(job)
    if not log['complete']:
        raise RuntimeError(f'{job.name}: training paused at {log["steps"]}/{log["total"]}; rerun to resume')
    with checkpoint.open('rb') as file:
        if file.readline(64).rstrip() == b'version https://git-lfs.github.com/spec/v1':
            raise RuntimeError(f'{checkpoint} is a Git LFS pointer; run git lfs pull to fetch the checkpoint')
    with staged_directory(output) as stage:
        shutil.copytree(progress, stage, ignore=shutil.ignore_patterns('resume'))
        (stage / 'provenance.json').write_text(json.dumps(provenance(job) | dict(sessions=log['sessions']),
                                                          indent=2) + '\n')


def status(jobs: list[Job]) -> list[dict]:
    rows = []
    for job in jobs:
        log = read_progress(job)
        published = (Path('data/jobs') / job.name / 'train').exists()
        total = job.training_spec()['training'].get('steps', 256)
        steps = log['steps'] if log else 0
        state = ('published' if published else 'complete' if log and log['complete']
                 else 'paused' if steps else 'not started')
        latest = (log or {}).get('latest', {})
        reward = latest.get('episode_return', latest.get('episode_return_mean'))
        rows.append(dict(job=job.name, algorithm=job.algorithm, state=state, steps=steps, total=total,
                         percent=100 * steps / total, hours=log['hours'] if log else 0.0,
                         sessions=len(log['sessions']) if log else 0,
                         machines=sorted({s['machine'] for s in log['sessions']}) if log else [],
                         level=log['curriculum']['level'] + 1 if log and 'curriculum' in log else None,
                         episode_return=reward))
    return rows


def format_status(rows: list[dict]) -> str:
    header = ('job', 'algorithm', 'state', 'transitions', '%', 'hours', 'sessions', 'level', 'return', 'machines')
    table = [header] + [(row['job'], row['algorithm'], row['state'], f"{row['steps']:,}/{row['total']:,}",
                         f"{row['percent']:.1f}", f"{row['hours']:.2f}", str(row['sessions']),
                         str(row['level'] or '-'),
                         '-' if row['episode_return'] is None else f"{row['episode_return']:.2f}",
                         ', '.join(row['machines']) or '-') for row in rows]
    widths = [max(len(line[i]) for line in table) for i in range(len(header))]
    return '\n'.join('  '.join(cell.ljust(width) for cell, width in zip(line, widths)).rstrip() for line in table)


def summary_line(row: dict) -> str:
    return (f"progress({row['job']}): {row['steps']:,}/{row['total']:,} transitions ({row['percent']:.1f}%), "
            f"{row['hours']:.2f} h over {row['sessions']} session{'s' if row['sessions'] != 1 else ''}")


def curve_checkpoints(job: Job, train: Path) -> dict[int, Path]:
    """The first snapshot at or after each multiple of `curve.every`, plus the final weights."""
    from maton.algorithms import algorithm
    import re
    assert job.curve is not None
    spec = algorithm(job.algorithm)
    pattern = re.compile(re.escape(spec.snapshot).replace(r'\{step\}', '([0-9]+)') + '$')
    snapshots = sorted((int(match[1]), path) for path in train.rglob('*')
                       if (match := pattern.search(path.relative_to(train).as_posix())))
    total = int(json.loads((train / 'run.json').read_text())['training']['steps'])
    chosen = {}
    for target in range(job.curve.every, total, job.curve.every):
        if found := next(((step, path) for step, path in snapshots if step >= target), None):
            chosen[found[0]] = found[1]
    chosen[total] = spec.checkpoint(train)
    return dict(sorted(chosen.items()))


def build_curve(job: Job, train: Path, output: Path) -> None:
    """Success rate on every level at each curve checkpoint: shows transfer and forgetting."""
    use_evaluation_platform(job.algorithm)
    from maton.algorithms import algorithm
    from maton.config import load_run
    from maton.plots import plot_curve
    from maton.replay import evaluate
    assert job.curve is not None
    config = load_run(train)
    env, trainer = config.environment(), algorithm(config.algorithm).load()
    names = [level.name for level in env.curriculum.levels]
    rows = []
    with staged_directory(output) as stage, tempfile.TemporaryDirectory() as scratch:
        for step, checkpoint in curve_checkpoints(job, train).items():
            agent = trainer.load_agent(checkpoint)
            rates = []
            for level in range(len(names)):
                summary = evaluate(env, agent, Path(scratch) / f'{step}-{level}', job.curve.seed,
                                   job.curve.episodes, level)
                rates.append(summary['successes'] / summary['episodes'])
            rows.append(dict(steps=step, success_rate=rates))
            print(f'curve {step}: ' + ' '.join(f'{rate:.0%}' for rate in rates), flush=True)
        stage.mkdir()
        curve = dict(job=job.name, levels=names, settings=job.curve.spec(), checkpoints=rows)
        (stage / 'curve.json').write_text(json.dumps(curve, indent=2) + '\n')
        plot_curve(curve, stage / 'curve.png')


def evaluation_environments(config: Config, evaluations: dict[str, Evaluation]) -> dict[str, Any]:
    """Each evaluation's environment: the training one, or a copy with the evaluation's
    held-out curriculum and env overrides. Equal overrides share one (compiled) environment."""
    from maton.curriculum import CurriculumConfig
    base = config.environment()
    built: dict[str, Any] = {}
    result = {}
    for name, evaluation in evaluations.items():
        if evaluation.curriculum is None and not evaluation.env and evaluation.face is None:
            result[name] = base
            continue
        curriculum = (config.curriculum if evaluation.curriculum is None
                      else CurriculumConfig.load(Path(evaluation.curriculum)).to_dict())
        walker = config.walker if evaluation.face is None else config.walker | {'face': asdict(evaluation.face)}
        overrides = replace(config, env=config.env | evaluation.env, curriculum=curriculum, walker=walker)
        key = json.dumps([overrides.env, overrides.curriculum, walker.get('face')], sort_keys=True)
        if key not in built:
            built[key] = overrides.environment()
        env = result[name] = built[key]
        if (env.observation_size, env.action_size) != (base.observation_size, base.action_size):
            raise ValueError(f'{name}: evaluation overrides change the observation or action size')
    return result


def build_evaluations(job: Job, train: Path, output: Path) -> None:
    """Every named evaluation in one process: each environment compiles once, and each
    checkpoint loads once however many evaluations share it."""
    use_evaluation_platform(job.algorithm)
    from maton.algorithms import algorithm
    from maton.config import load_run
    from maton.replay import evaluate
    from maton.walker import WalkerConfig
    checkpoints = {name: job.checkpoint(train, evaluation) for name, evaluation in job.evaluations.items()}
    if missing := sorted({str(path) for path in checkpoints.values() if not path.is_file()}):
        raise ValueError(f'Checkpoints do not exist: {missing}; use actual saved transition counts')
    config = load_run(train)
    # The visual anchor can be edited independently of the saved training environment.
    walker = WalkerConfig.load(job.reference('walker'))
    if walker.name == config.walker['name']:
        config.walker.pop('face', None)
        if walker.face is not None:
            config.walker['face'] = asdict(walker.face)
    envs, trainer = evaluation_environments(config, job.evaluations), algorithm(config.algorithm).load()
    agents: dict[str, Any] = {}
    with staged_directory(output) as stage:
        for name, evaluation in job.evaluations.items():
            env, options = envs[name], evaluation.agent_options()
            key = json.dumps([str(checkpoints[name]), options], sort_keys=True)
            if key not in agents:
                agents[key] = trainer.load_agent(checkpoints[name], **options)
            agent = agents[key]
            level = evaluation.level - 1 if evaluation.level is not None else agent.curriculum_level
            if not 0 <= level < len(env.curriculum.levels):
                raise ValueError(f'{name}: level {level + 1} is outside this curriculum')
            summary = evaluate(env, agent, stage / name, evaluation.seed, evaluation.episodes, level)
            (stage / name / 'evaluation.json').write_text(json.dumps(evaluation.spec(), indent=2) + '\n')
            print(f'{name}: {summary["successes"]}/{summary["episodes"]} successes', flush=True)


def build_render(episode: Path, output: Path) -> None:
    from maton.rendering import render_episode
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.render-', dir=output.parent) as temporary:
        stage = Path(temporary) / 'episode.mp4'
        render_episode(episode, stage)
        stage.replace(output)


def build_trace(episode: Path, output: Path) -> None:
    from maton.rendering import trace_episode
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.trace-', dir=output.parent) as temporary:
        stage = Path(temporary) / 'episode.json'
        stage.write_text(json.dumps(trace_episode(episode), separators=(',', ':')))
        stage.replace(output)


def build_preview(walker: Path, pose: str, output: Path) -> None:
    from maton.preview import preview_walker
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.preview-', dir=output.parent) as temporary:
        stage = Path(temporary) / 'preview.png'
        preview_walker(walker, stage, neutral=pose == 'neutral')
        stage.replace(output)


def build_level_preview(curriculum: Path, level: int, seed: int, output: Path) -> None:
    from maton.preview import preview_level
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.preview-', dir=output.parent) as temporary:
        stage = Path(temporary) / 'preview.png'
        preview_level(curriculum, stage, level=level, seed=seed)
        stage.replace(output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='stage', required=True)
    for name in ('train', 'evaluate', 'curve'):
        command = commands.add_parser(name)
        command.add_argument('--config', type=Path, required=True)
        command.add_argument('--seed', type=int)
        command.add_argument('--output', type=Path, required=True)
        if name != 'train':
            command.add_argument('--train', type=Path, required=True)
    for name in ('render', 'trace'):
        command = commands.add_parser(name)
        command.add_argument('--episode', type=Path, required=True)
        command.add_argument('--output', type=Path, required=True)
    session = commands.add_parser('session', help='Train a job from its progress; pause on --hours/--steps/Ctrl-C')
    session.add_argument('--job', required=True, help='Run name under data/jobs')
    session.add_argument('--hours', type=float)
    session.add_argument('--steps', type=int)
    report = commands.add_parser('status', help='Training progress of every job')
    report.add_argument('--job', help='Only this job name')
    report.add_argument('--oneline', action='store_true', help='Commit-message summary')
    publish = commands.add_parser('share', help="Commit a job's progress so another machine can resume it")
    publish.add_argument('--job', required=True)
    preview = commands.add_parser('preview')
    preview.add_argument('--walker', type=Path, required=True)
    preview.add_argument('--pose', choices=('zero', 'neutral'), required=True)
    preview.add_argument('--output', type=Path, required=True)
    level_preview = commands.add_parser('preview-level')
    level_preview.add_argument('--curriculum', type=Path, required=True)
    level_preview.add_argument('--level', type=int, required=True)
    level_preview.add_argument('--seed', type=int, required=True)
    level_preview.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    root = Path('configs/jobs')
    if args.stage == 'train':
        build_train(Job.load(args.config, seed=args.seed), args.output)
    elif args.stage == 'evaluate':
        build_evaluations(Job.load(args.config, seed=args.seed), args.train, args.output)
    elif args.stage == 'curve':
        build_curve(Job.load(args.config, seed=args.seed), args.train, args.output)
    elif args.stage == 'session':
        job = Job.run(root, args.job)
        log = run_session(job, args.hours, args.steps)
        print(summary_line(status([job])[0]) + (' (complete)' if log['complete'] else ''))
    elif args.stage == 'status':
        jobs = (list(Job.named(root, args.job)) if args.job else
                [job for path in sorted(root.rglob('*.toml')) for job in Job.runs(path)])
        rows = status(jobs)
        print(summary_line(rows[0]) if args.oneline else format_status(rows))
    elif args.stage == 'share':
        share(Job.run(root, args.job))
    elif args.stage == 'render':
        build_render(args.episode, args.output)
    elif args.stage == 'trace':
        build_trace(args.episode, args.output)
    elif args.stage == 'preview-level':
        try:
            build_level_preview(args.curriculum, args.level, args.seed, args.output)
        except ValueError as exc:
            level_preview.error(str(exc))
    else:
        build_preview(args.walker, args.pose, args.output)


if __name__ == '__main__':
    main()
