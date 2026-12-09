"""Exercise Snakemake's DAG and rerun policy with cheap stand-in builders."""

import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest


@pytest.fixture
def workflow(tmp_path):
    shutil.copy('Snakefile', tmp_path)
    shutil.copy('uv.lock', tmp_path)
    shutil.copytree('configs', tmp_path / 'configs')
    shutil.copytree('profiles', tmp_path / 'profiles')
    # Isolate source edits used to exercise the manual rebuild policy.
    shutil.copytree('src', tmp_path / 'src', ignore=shutil.ignore_patterns('__pycache__'))
    binary = tmp_path / 'bin'
    binary.mkdir()
    runner = binary / 'uv'
    runner.write_text(f'#!{sys.executable}\n' + '''
import json
from pathlib import Path
import sys
from maton.jobs import Job, fingerprint

# Skip uv options before the Python command.
module, *rest = sys.argv[sys.argv.index('-m') + 1:]
stage = rest.pop(0) if module == 'maton.workflow' else module
args = dict(zip(rest[::2], rest[1::2]))
output = Path(args['--output'])
if stage == 'train':
    job = Job.load(args['--config'], seed=int(args['--seed']))
    output.mkdir(parents=True)
    (output / 'provenance.json').write_text(json.dumps({'training_fingerprint': fingerprint(job.training_spec())}))
elif stage == 'evaluate':
    for name in Job.load(args['--config'], seed=int(args['--seed'])).evaluations:
        (output / name).mkdir(parents=True)
        (output / name / 'summary.json').write_text('{}')
else:
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text('stand-in artifact')
''')
    runner.chmod(0o755)
    environment = dict(os.environ, PATH=f'{binary}{os.pathsep}{os.environ["PATH"]}',
                       XDG_CACHE_HOME=str(tmp_path / 'cache'))
    environment.pop('PYTHONPATH', None)

    def run(*args, success=True):
        result = subprocess.run([sys.executable, '-m', 'snakemake', '--cores', '1',
                                 '--runtime-source-cache-path', str(tmp_path / 'source-cache'), *args],
                                cwd=tmp_path, env=environment, capture_output=True, text=True)
        output = result.stdout + result.stderr
        if success:
            assert result.returncode == 0, output
        else:
            assert result.returncode != 0, output
        return output

    return tmp_path, run


def test_dag_and_stage_invalidation(workflow):
    root, run = workflow
    first = run()
    assert 'localrule train:' in first and 'localrule evaluate:' in first and 'localrule render:' in first
    assert 'localrule plot:' in first
    assert 'Nothing to be done' in run('-n')
    path = root / 'configs/jobs/smoke-ppo.toml'
    path.write_text(path.read_text().replace('render = [0]', 'render = []'))
    assert 'Nothing to be done' in run('-n')
    path.write_text(path.read_text().replace('episodes = 1', 'episodes = 2'))
    planned = run('-n')
    assert 'rule evaluate:' in planned and 'rule train:' not in planned
    run()
    # Requesting an additional video uses existing trajectories only.
    planned = run('data/jobs/smoke-ppo/render/level-1-seed1001.mp4', '-n')
    assert 'rule render:' in planned and 'rule evaluate:' not in planned and 'rule train:' not in planned
    run('data/jobs/smoke-ppo/render/level-1-seed1002.mp4', '-n', success=False)
    planned = run('data/jobs/smoke-ppo/trace/level-1-seed1001.json', '-n')
    assert 'rule trace:' in planned and 'rule evaluate:' not in planned and 'rule train:' not in planned
    run('data/jobs/smoke-ppo/trace/level-1-seed1002.json', '-n', success=False)
    # Configuration identity survives loss of local Snakemake metadata.
    shutil.rmtree(root / '.snakemake')
    path.write_text(path.read_text().replace('steps = 16', 'steps = 32'))
    assert 'new job name' in run('-n', success=False)


def test_evaluation_overrides_rerun_evaluations_but_never_training(workflow):
    root, run = workflow
    run()
    path = root / 'configs/jobs/smoke-ppo.toml'
    path.write_text(path.read_text() + '\n[evaluations.ood-nml]\nlevel = 2\n'
                    'curriculum = "../curricula/no-mans-land-v2.toml"\n'
                    'env = { terrain_relative_height = true, gravity_scale = 0.8 }\n')
    planned = run('-n')
    assert 'rule evaluate:' in planned and 'rule train:' not in planned
    run()
    assert (root / 'data/jobs/smoke-ppo/eval/ood-nml/summary.json').is_file()


def test_zero_shot_uses_shared_checkpoint_without_training(workflow):
    root, run = workflow
    progress = root / 'data/jobs/biped-ppo-v4-s0/progress'
    progress.mkdir(parents=True)
    for name in ('policy.eqx', 'policy.json', 'run.json'):
        (progress / name).write_text('stand-in artifact')

    args = ('--config', 'job=zero-shot/biped-ppo-v4-nml-v1')
    built = run(*args)
    assert 'localrule zero_shot:' in built and 'localrule train:' not in built
    assert '--train data/jobs/biped-ppo-v4-s0/progress' in built
    output = root / 'data/jobs/zero-shot/biped-ppo-v4-nml-v1-s0/zero-shot'
    assert (output / 'nml-v1/summary.json').is_file()
    assert 'Nothing to be done' in run('-n', *args)
    config = root / 'configs/jobs/zero-shot/biped-ppo-v4-nml-v1.toml'
    config.write_text(config.read_text().replace('episodes = 10', 'episodes = 10\nrender = [7]'))
    rendered = run(*args)
    assert 'localrule render:' in rendered and 'localrule zero_shot:' not in rendered
    assert '--episode data/jobs/zero-shot/biped-ppo-v4-nml-v1-s0/zero-shot/nml-v1/episode-0007' in rendered
    assert output.parent.joinpath('render/nml-v1-seed1007.mp4').is_file()
    config.write_text(config.read_text().replace('episodes = 10', 'episodes = 11'))
    planned = run('-n', *args)
    assert 'rule zero_shot:' in planned and 'rule train:' not in planned


def test_protected_training_and_preview_target(workflow):
    root, run = workflow
    run('data/jobs/smoke-ppo/train')
    assert 'protected' in run('data/jobs/smoke-ppo/train', '--forcerun', 'train', success=False).lower()
    source = root / 'src/maton/ppo.py'
    source.write_text(source.read_text() + '\n# changed training implementation\n')
    assert 'Nothing to be done' in run('data/jobs/smoke-ppo/train')
    preview = 'data/walkers/quadruped/neutral.png'
    run(preview)
    assert (root / preview).is_file()
    assert 'Nothing to be done' in run(preview, '-n')


def test_level_preview_uses_resolved_curriculum_without_training(workflow):
    root, run = workflow
    child = root / 'configs/jobs/head-hitters/preview-test.toml'
    child.write_text('extends = "head-hitters/ppo"\n')
    targets = [
        'data/evals/duck/levels/level-1-seed1000.png',
        'data/curricula/head-hitters/levels/level-6-seed1000.png',
        'data/jobs/head-hitters/preview-test/levels/level-6-seed1000.png',
    ]
    built = run(*targets)
    assert built.count('localrule preview_level:') == 3
    assert 'localrule train:' not in built and 'localrule evaluate:' not in built
    assert built.count('--curriculum configs/evals/duck.toml') == 1
    assert built.count('head-hitters.toml --level 6 --seed 1000') == 2
    assert 'Nothing to be done' in run(*targets, '-n')
    curriculum = root / 'configs/curricula/head-hitters.toml'
    curriculum.write_text(curriculum.read_text().replace('block_height = 0.1', 'block_height = 0.11', 1))
    assert run(*targets, '-n').count('rule preview_level:') == 2


def test_source_changes_need_explicit_rebuilds(workflow):
    root, run = workflow
    run()
    preview = 'data/walkers/quadruped/neutral.png'
    run(preview)
    for source in (root / 'src').rglob('*.py'):
        source.write_text(source.read_text() + '\n# implementation changed\n')
    assert 'Nothing to be done' in run('-n')
    assert 'Nothing to be done' in run(preview, '-n')

    video = 'data/jobs/smoke-ppo/render/level-1-seed1000.mp4'
    episode = root / 'data/jobs/smoke-ppo/eval/level-1/summary.json'
    original = episode.read_bytes(), episode.stat().st_mtime_ns
    rebuilt = run(video, '-f')
    assert 'localrule render:' in rebuilt
    assert 'localrule train:' not in rebuilt and 'localrule evaluate:' not in rebuilt
    assert (episode.read_bytes(), episode.stat().st_mtime_ns) == original
    assert 'Nothing to be done' in run('-n')

    # Data dependencies still invalidate the video without a force flag.
    newer = (root / video).stat().st_mtime + 10
    os.utime(episode.parent.parent / '.snakemake_timestamp', (newer, newer))
    planned = run(video, '-n')
    assert 'rule render:' in planned
    assert 'rule train:' not in planned and 'rule evaluate:' not in planned


def test_inherited_continuation_dag_and_semantic_changes(workflow):
    root, run = workflow
    jobs = root / 'configs/jobs'
    child = jobs / 'harder.toml'
    child.write_text('extends = "smoke-ppo"\ncontinue_from = {job = "smoke-ppo"}\n[training]\nsteps = 32\n')
    target = 'data/jobs/harder/train'
    planned = run(target, '-n')
    assert 'wildcards: job=smoke-ppo' in planned and 'wildcards: job=harder' in planned
    built = run(target)
    assert built.index('wildcards: job=smoke-ppo') < built.index('wildcards: job=harder')
    assert 'Nothing to be done' in run(target, '-n')
    base = jobs / 'smoke-ppo.toml'
    base.write_text(base.read_text().replace('render = [0]', 'render = []'))
    assert 'Nothing to be done' in run(target, '-n')
    base.write_text(base.read_text().replace('steps = 16', 'steps = 24'))
    assert 'new job name' in run(target, '-n', success=False)


def test_inheritance_alone_does_not_train_parent(workflow):
    root, run = workflow
    (root / 'configs/jobs/variant.toml').write_text('extends = "smoke-ppo"\nseeds = [3]\n')
    planned = run('data/jobs/variant-s3/train', '-n')
    assert 'wildcards: job=variant-s3' in planned
    assert 'wildcards: job=smoke-ppo' not in planned


def test_seed_array_builds_independent_runs(workflow):
    root, run = workflow
    path = root / 'configs/jobs/replicas.toml'
    path.write_text('extends = "smoke-ppo"\nseeds = [4, 7]\nrender_seeds = [7]\n')
    built = run('--config', 'job=replicas')
    assert '--seed 4 --output data/jobs/replicas-s4/train' in built
    assert '--seed 7 --output data/jobs/replicas-s7/train' in built
    assert built.count('localrule evaluate:') == 2
    assert built.count('localrule render:') == 1
    assert (root / 'data/jobs/replicas-s7/render/level-1-seed1000.mp4').is_file()
    path.write_text(path.read_text().replace('[4, 7]', '[4, 7, 10]'))
    planned = run('--config', 'job=replicas', '-n')
    assert planned.count('rule train:') == 1 and 'wildcards: job=replicas-s10' in planned
    assert 'Nothing to be done' in run('--config', 'job=replicas-s7', '-n')


def test_advanced_job_and_profile_include_parent_training(workflow):
    _, run = workflow
    planned = run('--config', 'job=advanced/biped-tdmpc2-NML-s0',
                  '--profile', 'profiles/advanced', '-n')
    assert 'wildcards: job=biped-tdmpc2-v4-s0' in planned
    assert 'wildcards: job=advanced/biped-tdmpc2-NML-s0' in planned
    assert 'mem_mb=16384' in planned and 'runtime=4320' in planned
    assert 'evaluation=level-7' not in planned
    assert 'evaluation=no-mans-land' in planned


def test_status_shows_window_return_and_speed_for_continual_runs(monkeypatch):
    from maton import workflow
    from maton.jobs import Job

    job = Job.load('configs/jobs/continual/biped-dreamer.toml')
    log = dict(steps=800_000, complete=False, hours=1.0, sessions=[], curriculum=dict(level=2),
               latest=dict(window_return=12.5, mean_speed=0.75))
    monkeypatch.setattr(workflow, 'read_progress', lambda _: log)
    rows = workflow.status([job])
    assert rows[0]['episode_return'] == 12.5 and rows[0]['mean_speed'] == 0.75
    assert '12.50 @ 0.75 m/s' in workflow.format_status(rows)
