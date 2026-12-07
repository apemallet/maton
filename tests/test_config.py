import json
from pathlib import Path

import pytest

from maton.config import Config, load_run, save_run


def test_root_configs_and_resolved_snapshot(tmp_path):
    config = Config.load("configs/jobs/smoke-ppo.toml")
    assert len(config.resolved()["curriculum"]["levels"]) == 7
    assert config.resolved()["training"]["steps"] == 16
    output = tmp_path / "run"
    save_run(config, output)
    restored = load_run(output)
    assert restored.algorithm == "ppo"
    assert restored.resolved() == config.resolved()
    assert "dreamer" not in json.loads((output / "run.json").read_text())
    assert json.loads((output / "run.json").read_text())["env"]["lidar_count"] == 9
    with pytest.raises(FileExistsError):
        save_run(config, output)
    Config.load("configs/jobs/biped-ppo-v4.toml", seed=0)


@pytest.mark.parametrize("contents", ["[unknown]\nx=1", "[env]\nlidar_counts=9",
                                     "[terrain]\nblock_frequency=0.9\ngap_frequency=0.9",
                                     "[ppo]\nupdates=4", "[dreamer]\ncheckpoint_every=1",
                                     "[training]\nsteps=0"])
def test_reject_bad_config(tmp_path, contents):
    path = tmp_path / "bad.toml"
    walker = Path("configs/walkers/basic.toml").resolve().as_posix()
    reference = Path("configs/curricula/walker.toml").resolve().as_posix()
    path.write_text(f'algorithm = "ppo"\nwalker = "{walker}"\ncurriculum = "{reference}"\n' + contents)
    with pytest.raises((ValueError, TypeError)):
        Config.load(path)


def test_walker_reference_is_relative_and_snapshot_is_self_contained(tmp_path):
    source = Path("configs/walkers/quadruped.toml")
    structure = tmp_path / "structure.toml"
    structure.write_text(source.read_text())
    curriculum = Path("configs/curricula/walker.toml").resolve().as_posix()
    job = tmp_path / "job.toml"
    job.write_text(f'algorithm = "ppo"\nwalker = "structure.toml"\ncurriculum = "{curriculum}"\n')
    config = Config.load(job)
    assert config.environment().action_size == 8
    output = tmp_path / "run"
    save_run(config, output)
    structure.unlink()
    restored = load_run(output)
    assert restored.resolved() == config.resolved()
    assert restored.environment().action_size == 8


def test_job_requires_walker(tmp_path):
    job = tmp_path / "job.toml"
    job.write_text('algorithm = "ppo"\ncurriculum = "unused.toml"\n')
    with pytest.raises(ValueError, match="walker"):
        Config.load(job)


def test_legacy_snapshot_with_every_trainer_table_loads(tmp_path):
    config = Config.load("configs/jobs/smoke-ppo.toml")
    output = tmp_path / "run"
    save_run(config, output)
    values = json.loads((output / "run.json").read_text())
    values["dreamer"] = {"hidden": 32}
    (output / "run.json").write_text(json.dumps(values))
    assert load_run(output).resolved() == config.resolved()


def test_symmetry_config_validation_and_fingerprint(tmp_path):
    from maton.jobs import Job, fingerprint
    from maton.training import TrainingConfig

    with pytest.raises(ValueError, match="boolean"):
        TrainingConfig(symmetry="yes")  # type: ignore[arg-type]

    job = Job.load("configs/jobs/smoke-ppo.toml")
    base_fp = fingerprint(job.training_spec())

    biped_walker = Path("configs/walkers/biped.toml").resolve().as_posix()
    curriculum = Path("configs/curricula/walker.toml").resolve().as_posix()
    sym_job = tmp_path / "sym.toml"
    sym_job.write_text(
        f'algorithm = "ppo"\nwalker = "{biped_walker}"\ncurriculum = "{curriculum}"\n[training]\nsymmetry = true\n'
    )
    loaded = Job.load(sym_job)
    assert loaded.config().resolved()["training"]["symmetry"] is True

    plain_job = tmp_path / "plain.toml"
    plain_job.write_text(f'algorithm = "ppo"\nwalker = "{biped_walker}"\ncurriculum = "{curriculum}"\n')
    assert fingerprint(loaded.training_spec()) != fingerprint(Job.load(plain_job).training_spec())
    assert fingerprint(Job.load("configs/jobs/smoke-ppo.toml").training_spec()) == base_fp

    asym_walker = tmp_path / "asym.toml"
    asym_walker.write_text(
        'name = "asym"\n'
        '[[bodies]]\nname = "torso"\n[[bodies.geoms]]\ntype = "sphere"\nsize = [0.1]\nmass = 1.0\n'
        '[[bodies]]\nname = "leg"\nparent = "torso"\npos = [0, 0.1, -0.1]\n'
        '[bodies.joint]\nname = "hip"\nrange = [-1, 1]\n[bodies.joint.motor]\n'
        '[[bodies.geoms]]\ntype = "sphere"\nsize = [0.05]\nmass = 0.5\n'
    )
    bad_job = tmp_path / "bad-sym.toml"
    bad_job.write_text(
        f'algorithm = "ppo"\nwalker = "{asym_walker}"\ncurriculum = "{curriculum}"\n[training]\nsymmetry = true\n'
    )
    with pytest.raises(ValueError, match="mirror-symmetric"):
        Config.load(bad_job)
