import json
from pathlib import Path

import pytest

from maton import rendering, web
from maton.jobs import Job


def write_job(configs: Path, name: str) -> Job:
    source = Path('configs/jobs/smoke-ppo.toml')
    job = Job.load(source)
    contents = source.read_text()
    for kind in ('walker', 'curriculum'):
        contents = contents.replace(str(job.settings[kind]), job.reference(kind).resolve().as_posix())
    configs.mkdir(exist_ok=True)
    (configs / f'{name}.toml').write_text(contents)
    return Job.load(configs / f'{name}.toml')


def record(runs: Path, job: Job, *, mass=1.0, success=True):
    folder = runs / job.name / 'eval' / 'level-1'
    episode = folder / 'episode-0000'
    episode.mkdir(parents=True)
    (episode / 'episode.json').write_text(json.dumps(dict(
        seed=1000, steps=50, dt=0.04, success=success, distance=8.123, level_name='flat-walking',
        physics=dict(friction=1.0, mass=mass, strength=1.0, gravity=1.0))))
    (episode / 'model.xml').write_text('<mujoco/>')
    (episode / 'trajectory.npz').write_bytes(b'stub')
    (folder / 'summary.json').write_text(json.dumps(dict(success_rate=0.5, mean_distance=4.0, episodes=2)))


@pytest.fixture
def traced(monkeypatch):
    """Stand in for MuJoCo geometry: every episode ran on the same 12 m floor."""
    monkeypatch.setattr(rendering, 'trace_episode', lambda episode, digits=4: dict(
        dt=0.04, terrain=[[-2.0, 12.0, -1.0, 0.0]], geoms=[], frames=[[0.0, 1.0, 0.0]]))


def test_runs_on_identical_courses_are_grouped(tmp_path, traced):
    configs, runs, output = tmp_path / 'configs', tmp_path / 'runs', tmp_path / 'web'
    record(runs, write_job(configs, 'alpha'))
    record(runs, write_job(configs, 'beta'), success=False)
    record(runs, write_job(configs, 'heavy'), mass=1.25)

    index = web.build(output, configs, runs)

    assert index == json.loads((output / 'index.json').read_text())
    assert [run['id'] for run in index['runs']] == ['alpha', 'beta', 'heavy']
    assert index['runs'][0]['evaluations']['level-1'] == dict(successRate=0.5, meanDistance=4.0, episodes=2)
    nominal, heavy = sorted(index['courses'], key=lambda course: len(course['physics']))
    assert [replay['run'] for replay in nominal['replays']] == ['alpha', 'beta']
    assert (nominal['physics'], heavy['physics']) == ({}, {'mass': 1.25})
    assert nominal['finish'] < 12.0
    for course in index['courses']:
        for replay in course['replays']:
            assert (output / replay['file']).is_file()


def test_only_recorded_non_smoke_episodes_are_published(tmp_path):
    configs, runs = tmp_path / 'configs', tmp_path / 'runs'
    record(runs, write_job(configs, 'alpha'))
    record(runs, write_job(configs, 'smoke-thing'))
    write_job(configs, 'untrained')

    assert [job.name for job, _, _ in web.saved_episodes(configs, runs)] == ['alpha']
    assert {path.name for path in web.sources(configs, runs)} == {
        'episode.json', 'model.xml', 'trajectory.npz', 'summary.json'}


def test_unfetched_lfs_rollouts_fail_loudly(tmp_path, traced):
    configs, runs = tmp_path / 'configs', tmp_path / 'runs'
    job = write_job(configs, 'alpha')
    record(runs, job)
    pointer = runs / job.name / 'eval' / 'level-1' / 'episode-0000' / 'trajectory.npz'
    pointer.write_bytes(web.LFS_POINTER + b'.com/spec/v1\n')

    with pytest.raises(RuntimeError, match='git lfs pull'):
        web.build(tmp_path / 'web', configs, runs)


def test_nothing_recorded_is_an_error(tmp_path):
    configs = tmp_path / 'configs'
    write_job(configs, 'alpha')
    with pytest.raises(ValueError, match='No recorded episodes'):
        web.build(tmp_path / 'web', configs, tmp_path / 'runs')
