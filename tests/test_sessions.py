import json
from pathlib import Path
import shutil
import signal
from types import SimpleNamespace

import jax
import pytest

from maton.jobs import Job
from maton.sessions import Pause
from maton.training import training_devices
from maton.workflow import format_status, run_session, status, summary_line


def test_automatic_training_devices_choose_a_compatible_gpu_group(monkeypatch):
    gpus = [SimpleNamespace(platform='gpu', id=index) for index in range(6)]
    monkeypatch.setattr(jax, 'local_devices', lambda **_: gpus)
    assert training_devices(None, 12, 24) == gpus
    assert training_devices(None, 8, 16) == gpus[:4]
    assert training_devices(False, 8, 16) == []
    with pytest.raises(ValueError, match='divisible'):
        training_devices(True, 8, 16)
    cpus = [SimpleNamespace(platform='cpu', id=index) for index in range(2)]
    monkeypatch.setattr(jax, 'local_devices', lambda **_: cpus)
    assert training_devices(None, 8, 16) == cpus[:1]
    assert training_devices(True, 8, 16) == cpus


def test_pause_on_steps_and_first_interrupt():
    pause = Pause(steps=10)
    assert not pause(9) and pause(10)
    assert Pause(hours=0)(0)
    pause = Pause()
    with pause.catching_interrupt():
        signal.raise_signal(signal.SIGINT)  # os.kill terminates the process on Windows
        assert pause(0)


@pytest.fixture
def project(tmp_path, monkeypatch):
    shutil.copytree('configs', tmp_path / 'configs')
    shutil.copy('uv.lock', tmp_path)  # provenance digests it
    monkeypatch.chdir(tmp_path)
    return tmp_path


def test_sessions_accumulate_progress_and_reject_changed_settings(project):
    path = Path('configs/jobs/smoke-ppo.toml')
    path.write_text('seeds = [0, 7]\n' + path.read_text())
    job = Job.load(path, seed=7)
    log = run_session(job, steps=8)
    assert (log['steps'], log['complete'], len(log['sessions'])) == (8, False, 1)
    saved = project / 'data/jobs/smoke-ppo-s7/progress/run.json'
    assert json.loads(saved.read_text())['seed'] == 7
    row = status([job])[0]
    assert row['state'] == 'paused' and summary_line(row).startswith('progress(smoke-ppo-s7): 8/16 transitions (50.0%)')
    assert 'paused' in format_status([row])
    log = run_session(job)
    assert log['complete'] and [s['steps'] for s in log['sessions']] == [[0, 8], [8, 16]]
    path.write_text(path.read_text().replace('steps = 16', 'steps = 32'))
    with pytest.raises(ValueError, match='settings changed'):
        run_session(Job.load(path, seed=7))


def test_dreamer_resumes_a_run_with_the_old_device_default(project):
    job = Job.load('configs/jobs/smoke-dreamer.toml')
    assert run_session(job, steps=8)['steps'] == 8
    config_path = project / 'data/jobs/smoke-dreamer/progress/run.json'
    saved = json.loads(config_path.read_text())
    saved['dreamer']['multi_device'] = False
    config_path.write_text(json.dumps(saved))
    assert run_session(job)['complete']


def test_continued_job_uses_published_source_and_keeps_its_own_progress(project):
    from maton.workflow import build_train
    source = Job.load('configs/jobs/smoke-ppo.toml')
    build_train(source, Path('data/jobs/smoke-ppo/train'))
    path = Path('configs/jobs/harder.toml')
    path.write_text('extends = "smoke-ppo"\ncontinue_from = {job = "smoke-ppo"}\n'
                    '[training]\nsteps = 24\nlearning_rate = 0.00003\n')
    job = Job.load(path)
    first = run_session(job, steps=8)
    assert first['steps'] == 8 and not first['complete']
    assert first['total'] == 24
    final = run_session(job)
    assert final['steps'] == 24 and final['complete']
    assert [s['steps'] for s in final['sessions']] == [[0, 8], [8, 24]]


def test_publish_completed_training_without_restarting_trainer(project, monkeypatch):
    from maton import workflow

    job = Job.load('configs/jobs/smoke-ppo.toml')
    log = run_session(job)
    assert log['complete']
    progress = workflow.progress_directory(job)
    source = progress / 'policy.eqx'
    checkpoint = source.read_bytes()

    def unexpected_session(job):
        pytest.fail('Completed training should publish without calling the trainer')

    monkeypatch.setattr(workflow, 'run_session', unexpected_session)
    output = progress.with_name('train')
    source.write_bytes(b'version https://git-lfs.github.com/spec/v1\n')
    with pytest.raises(RuntimeError, match='git lfs pull'):
        workflow.build_train(job, output)
    assert not output.exists()

    source.write_bytes(checkpoint)
    workflow.build_train(job, output)
    assert (output / source.name).read_bytes() == checkpoint
