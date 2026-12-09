import json
from pathlib import Path

import pytest

from maton.algorithms import ALGORITHMS
from maton.jobs import Evaluation, Job, fingerprint
from maton.workflow import staged_directory


def copy_job(tmp_path):
    source = Path('configs/jobs/smoke-ppo.toml')
    contents = source.read_text()
    for kind in ('walker', 'curriculum'):
        job = Job.load(source)
        contents = contents.replace(str(job.settings[kind]), job.reference(kind).resolve().as_posix())
    path = tmp_path / 'test-job.toml'
    path.write_text(contents)
    return path


def test_all_jobs_resolve_with_only_their_selected_trainer():
    for path in Path('configs/jobs').rglob('*.toml'):
        for job in Job.runs(path):
            assert job.config().resolved()['training']['steps'] > 0
            assert (set(ALGORITHMS) - {job.algorithm}).isdisjoint(job.settings)


@pytest.mark.parametrize('seeds', ['0', '[]', '[-1]', '[true]', '["0"]', '[0, 0]'])
def test_invalid_training_seed_arrays(tmp_path, seeds):
    path = copy_job(tmp_path)
    path.write_text(f'seeds = {seeds}\n' + path.read_text())
    with pytest.raises(ValueError, match='seeds'):
        Job.runs(path)


def test_select_training_seed(tmp_path):
    path = copy_job(tmp_path)
    path.write_text('seeds = [7, 3]\n' + path.read_text())
    assert [job.name for job in Job.runs(path)] == ['test-job-s7', 'test-job-s3']
    assert Job.load(path, seed=3).config().seed == 3
    with pytest.raises(ValueError, match='select one training seed'):
        Job.load(path)
    with pytest.raises(ValueError, match='not configured'):
        Job.run(tmp_path, 'test-job-s5')


def test_head_hitters_jobs_share_the_course_rewards_and_budget():
    folder = Path('configs/jobs/head-hitters')
    shared = Job.load(folder / 'ppo.toml', seed=0)
    steps = shared.config().resolved()['training']['steps']
    for algorithm in ALGORITHMS:
        runs = Job.runs(folder / f'{algorithm}.toml')
        assert [run.seed for run in runs] == [0, 1, 2]
        job = runs[0]
        config = job.config().resolved()
        assert job.algorithm == algorithm
        assert job.source is None
        assert job.evaluations == shared.evaluations
        assert config['training']['steps'] == steps
        assert config['env']['fall_penalty'] == 5.0
        assert config['env']['upright_reward'] == 0.5
        course = config['curriculum']
        assert course['pain_penalty'] == 0.5
        assert {level['efficiency_penalty'] for level in course['levels']} == {2.0}
        levels = course['levels']
        assert [level['name'] for level in levels[4:]] == [
            'shallow-trenches', 'head-hitters', 'dangerous-gaps', 'treacherous-terrain',
        ]
        assert all(level['terrain']['head_hitter_frequency'] == 0 for level in levels[:5])
        assert all(level['terrain']['head_hitter_frequency'] > 0 for level in levels[5:])


@pytest.mark.parametrize('algorithm', ALGORITHMS)
def test_head_hitters_v2_only_lowers_clearance(algorithm):
    root = Path('configs/jobs')
    originals = Job.named(root, f'head-hitters/{algorithm}')
    forks = Job.named(root, f'head-hitters-v2/{algorithm}')
    assert [job.name for job in forks] == [f'head-hitters-v2/{algorithm}-s{seed}' for seed in (0, 1, 2)]
    for original, fork in zip(originals, forks, strict=True):
        assert original.evaluations == fork.evaluations
        expected = original.training_spec()
        terrain = expected['curriculum']['terrain']
        assert terrain['head_hitter_clearance'] == [1.04, 1.12]
        terrain['head_hitter_clearance'] = [0.94, 1.02]
        assert fork.training_spec() == expected


@pytest.mark.parametrize('algorithm', ALGORITHMS)
@pytest.mark.parametrize(('variant', 'table', 'key', 'value'), [
    ('symmetry', 'training', 'symmetry', True),
    ('dist', 'env', 'progress_mode', 'distance'),
])
def test_head_hitters_v2_forks_override_one_setting(algorithm, variant, table, key, value):
    root = Path('configs/jobs')
    originals = Job.named(root, f'head-hitters-v2/{algorithm}')
    fork_name = f'head-hitters-v2-{variant}/{algorithm}'
    forks = Job.named(root, fork_name)
    assert [job.name for job in forks] == [f'{fork_name}-s{seed}' for seed in (0, 1, 2)]
    for original, fork in zip(originals, forks, strict=True):
        assert fork.evaluations == original.evaluations
        expected = original.training_spec()
        expected[table][key] = value
        assert fork.training_spec() == expected
        assert fork.config().resolved()[table][key] == value


def test_stage_fingerprints_and_immutable_training(tmp_path):
    path = copy_job(tmp_path)
    original = Job.load(path)
    train = tmp_path / 'train'
    train.mkdir()
    signature = fingerprint(original.training_spec())
    (train / 'provenance.json').write_text(json.dumps({'training_fingerprint': signature}))
    path.write_text(path.read_text().replace('render = [0]', 'render = []'))
    rendered = Job.load(path)
    assert rendered.evaluations['level-1'].spec() == original.evaluations['level-1'].spec()
    rendered.assert_training_identity(train)
    path.write_text(path.read_text().replace('episodes = 1', 'episodes = 2'))
    evaluated = Job.load(path)
    assert evaluated.evaluations['level-1'].spec() != original.evaluations['level-1'].spec()
    evaluated.assert_training_identity(train)
    path.write_text(path.read_text().replace('steps = 16', 'steps = 32'))
    with pytest.raises(ValueError, match='new job name'):
        Job.load(path).assert_training_identity(train)


def test_shared_structure_changes_training_identity(tmp_path):
    path = copy_job(tmp_path)
    job = Job.load(path)
    structure = tmp_path / 'walker.toml'
    structure.write_text(job.reference('walker').read_text())
    path.write_text(path.read_text().replace(job.reference('walker').as_posix(), structure.as_posix()))
    before = fingerprint(Job.load(path).training_spec())
    # Formatting changes do not invalidate training; semantic changes do.
    structure.write_text(structure.read_text() + '\n# comment\n')
    assert fingerprint(Job.load(path).training_spec()) == before
    structure.write_text(structure.read_text().replace('name = "basic"', 'name = "renamed"'))
    assert fingerprint(Job.load(path).training_spec()) != before


@pytest.mark.parametrize('options', [dict(episodes=0), dict(episodes=True), dict(level=0),
                                     dict(seed=-1), dict(render=[1]), dict(render=[0, 0]),
                                     dict(checkpoint='../weights'), dict(checkpoint='step-12')])
def test_bad_evaluations(options):
    with pytest.raises(ValueError):
        Evaluation(**options)


@pytest.mark.parametrize('change', [lambda s: s.replace('algorithm = "ppo"', 'algorithm = "unknown"'),
                                   lambda s: s + '\n[typo]\nx = 1\n',
                                   lambda s: s.replace('level = 1', 'level = 999'),
                                   lambda s: s.replace('[ppo]', '[dreamer]')])
def test_bad_jobs(tmp_path, change):
    path = copy_job(tmp_path)
    path.write_text(change(path.read_text()))
    with pytest.raises((ValueError, TypeError)):
        Job.load(path)


def test_checkpoint_paths():
    train = Path('data/train')
    ppo = Job.load('configs/jobs/smoke-ppo.toml')
    dreamer = Job.load('configs/jobs/smoke-dreamer.toml')
    assert ppo.checkpoint(train, Evaluation()) == train / 'policy.eqx'
    assert dreamer.checkpoint(train, Evaluation()) == train / 'dreamer.pkl'
    checkpoint = Evaluation(checkpoint='step-00000008')
    assert ppo.checkpoint(train, checkpoint) == train / 'checkpoints/step-00000008.eqx'
    assert dreamer.checkpoint(train, checkpoint) == train / 'dreamer-00000008.pkl'


def test_staging_publishes_only_successful_artifacts(tmp_path):
    output = tmp_path / 'train'
    with pytest.raises(RuntimeError):
        with staged_directory(output) as stage:
            stage.mkdir()
            (stage / 'partial').write_text('partial')
            raise RuntimeError('failed job')
    assert not output.exists()
    assert list(tmp_path.iterdir()) == []
    with staged_directory(output) as stage:
        stage.mkdir()
        (stage / 'summary.json').write_text(json.dumps({'checkpoint': str(stage / 'policy.eqx')}))
    assert json.loads((output / 'summary.json').read_text())['checkpoint'] == str(output / 'policy.eqx')
    with pytest.raises(FileExistsError):
        with staged_directory(output) as stage:
            stage.mkdir()
    assert (output / 'summary.json').exists()


def test_inheritance_merges_tables_and_tracks_declaring_paths(tmp_path):
    base = copy_job(tmp_path)
    child = tmp_path / 'harder.toml'
    child.write_text('extends = "test-job"\nseeds = [7]\n[training]\nsteps = 32\n'
                     '[evaluations.level-1]\nrender = []\n')
    leaf = tmp_path / 'hardest.toml'
    leaf.write_text('extends = "harder"\n[training]\nlearning_rate = 0.00002\n')
    job = Job.load(leaf)
    assert Job.load(child).seed == 7
    assert job.seed == 0
    assert job.settings['training']['steps'] == 32
    assert job.settings['training']['checkpoint_every'] == Job.load(base).settings['training']['checkpoint_every']
    assert job.config().resolved()['training']['learning_rate'] == 0.00002
    assert job.evaluations['level-1'].render == ()
    assert job.config_paths == (base, child, leaf)
    assert job.reference('walker').resolve() == Job.load(base).reference('walker').resolve()
    before = fingerprint(job.training_spec())
    base.write_text(base.read_text().replace('steps = 16', 'steps = 64'))
    assert fingerprint(Job.load(leaf).training_spec()) == before  # overridden
    base.write_text(base.read_text().replace('checkpoint_every = 8', 'checkpoint_every = 4'))
    assert fingerprint(Job.load(leaf).training_spec()) != before


@pytest.mark.parametrize('field', ['extends = "test-job"', 'continue_from = {job = "test-job"}',
                                  'extends = "child"\n', 'continue_from = {job = "child"}'])
def test_job_dependency_cycles(tmp_path, field):
    base = copy_job(tmp_path)
    base.write_text(field + '\n' + base.read_text())
    (tmp_path / 'child.toml').write_text('extends = "test-job"\n')
    with pytest.raises(ValueError, match='cycle'):
        Job.load(base)


@pytest.mark.parametrize('field', ['extends = ["test-job"]', 'extends = "../test-job"',
                                  'continue_from = "test-job"', 'continue_from = {}',
                                  'continue_from = {job = "test-job", checkpoint = "step-12"}',
                                  'continue_from = {job = "test-job", typo = 1}'])
def test_invalid_job_dependencies(tmp_path, field):
    copy_job(tmp_path)
    child = tmp_path / 'child.toml'
    child.write_text(field + '\n')
    with pytest.raises(ValueError):
        Job.load(child)


def test_continuation_paths_and_identity(tmp_path):
    base = copy_job(tmp_path)
    path = tmp_path / 'child.toml'
    path.write_text('extends = "test-job"\ncontinue_from = {job = "test-job", checkpoint = "step-00000008"}\n')
    job = Job.load(path)
    assert job.source_train() == Path('data/jobs/test-job/train')
    assert job.initial_checkpoint() == Path('data/jobs/test-job/train/checkpoints/step-00000008.eqx')
    before = fingerprint(job.training_spec())
    base.write_text(base.read_text().replace('episodes = 1', 'episodes = 2'))
    assert fingerprint(Job.load(path).training_spec()) == before
    path.write_text(path.read_text().replace('step-00000008', 'final'))
    assert Job.load(path).initial_checkpoint() == Path('data/jobs/test-job/train/policy.eqx')
    assert fingerprint(Job.load(path).training_spec()) != before
    path.write_text(path.read_text().replace('extends = "test-job"', 'extends = "test-job"\nalgorithm = "sac"'))
    with pytest.raises(ValueError, match='same algorithm'):
        Job.load(path)


def test_advanced_job_resolves_root_references_and_has_its_own_evaluation():
    job = Job.load('configs/jobs/advanced/biped-tdmpc2-NML.toml')
    assert job.name == 'advanced/biped-tdmpc2-NML-s0'
    assert job.source is not None and job.source.name == 'biped-tdmpc2-v4-s0'
    assert job.source_train() == Path('data/jobs/biped-tdmpc2-v4-s0/train')
    assert set(job.evaluations) == {'no-mans-land', 'pass-04194304', 'pass-08388608',
                                    'pass-12582912', 'pass-final'}
    assert job.evaluations['no-mans-land'].level == 2
    assert job.config().resolved()['training']['steps'] == 16_777_216
    assert job.config().resolved()['training']['steps'] > job.source.config().resolved()['training']['steps']
    assert job.config().environment().observation_size == job.source.config().environment().observation_size


@pytest.mark.parametrize('algorithm', ['tdmpc2', 'dreamer'])
def test_nml_v2_jobs_share_curriculum_and_have_exact_evaluation_checkpoints(algorithm):
    from maton.curriculum import CurriculumConfig
    from maton.terrain import TerrainConfig

    job = Job.load(f'configs/jobs/advanced/biped-{algorithm}-NML-v2.toml')
    assert job.source is not None and job.source.name in {f'biped-{algorithm}-v4-s0', 'advanced/biped-tdmpc2-NML-s0'}
    levels = CurriculumConfig.load(job.reference('curriculum')).levels
    terrains = [level.terrain for level in levels]
    assert [terrain.central_gap_width for terrain in terrains if isinstance(terrain, TerrainConfig)] == [
        0.25, 0.45, 0.65, 0.85, 0.85,
    ]
    assert levels[-1].terrain == levels[-2].terrain
    assert [level.efficiency_penalty for level in levels] == [0, 0, 0, 0, 2]
    assert all((level.successes_required, level.window) == (15, 20) for level in levels)
    assert CurriculumConfig.load(job.reference('curriculum')).replay == 0
    trainer = job.config().trainer_config()
    assert trainer.multi_device
    training = job.settings['training']
    assert training['steps'] % trainer.num_envs == 0
    assert training['checkpoint_every'] % trainer.num_envs == 0
    for evaluation in job.evaluations.values():
        if evaluation.checkpoint != 'final':
            step = int(evaluation.checkpoint.removeprefix('step-'))
            assert step < training['steps'] and step % training['checkpoint_every'] == 0
    assert job.evaluations['hard-final'].level == 4
    assert job.evaluations['efficient-final'].level == 5
    if algorithm == 'dreamer':
        assert (trainer.train_every, trainer.replay_size) == (96, 1_048_576)
        assert trainer.batch_size * trainer.batch_length // trainer.train_every == 64  # replay ratio, as v4


def test_nested_source_artifacts_do_not_collide_with_root_job(tmp_path):
    from maton.workflow import progress_directory
    root = tmp_path / 'jobs'
    root.mkdir()
    base = copy_job(root)
    folder = root / 'advanced'
    folder.mkdir()
    (folder / 'test-job.toml').write_text('extends = "test-job"\nseeds = [2]\n')
    leaf = folder / 'child.toml'
    leaf.write_text('extends = "advanced/test-job"\ncontinue_from = {job = "advanced/test-job-s2"}\n')
    job = Job.load(leaf)
    assert job.source_train() == Path('data/jobs/advanced/test-job-s2/train')
    assert progress_directory(job) == Path('data/jobs/advanced/child/progress')
    assert progress_directory(Job.load(base)) == Path('data/jobs/test-job/progress')


def test_curve_settings_and_snapshot_selection(tmp_path):
    import json
    from maton.jobs import Curve
    from maton.workflow import curve_checkpoints
    path = tmp_path / 'sac-curve.toml'
    path.write_text(Path('configs/jobs/biped-sac-v4.toml').read_text()
                    .replace('"../walkers/', f'"{Path("configs/walkers").resolve().as_posix()}/')
                    .replace('"../curricula/', f'"{Path("configs/curricula").resolve().as_posix()}/')
                    + '\n[curve]\nevery = 262_144\nepisodes = 10\n')
    job = Job.load(path, seed=0)
    assert job.curve == Curve(every=262_144, episodes=10)
    assert Job.load('configs/jobs/biped-sac-v4.toml', seed=0).curve is None
    assert 'curve' not in job.training_spec()  # adding a curve never retrains
    assert Job.load('configs/jobs/advanced/biped-tdmpc2-NML.toml').curve is None
    train = tmp_path / 'train'
    (train / 'checkpoints').mkdir(parents=True)
    (train / 'run.json').write_text(json.dumps({'training': {'steps': 1_048_576}}))
    for step in (8_192, 262_144, 524_288 + 8_192, 1_048_576):
        (train / 'checkpoints' / f'step-{step:08d}.eqx').write_text('')
    chosen = curve_checkpoints(job, train)
    assert list(chosen) == [262_144, 532_480, 1_048_576]  # nothing between 786k and the final weights
    assert chosen[1_048_576] == train / 'sac.eqx'
    with pytest.raises(ValueError):
        Curve(every=0)


HELD_OUT = """[terrain]
slots = 1
block_frequency = 0
gap_frequency = 0

[[levels]]
name = "held-out"

[[levels]]
name = "held-out-two"

[levels.terrain]
block_frequency = 0.5
"""


def overridden_job(tmp_path, protocol):
    path = copy_job(tmp_path)
    (tmp_path / 'held-out.toml').write_text(HELD_OUT)
    path.write_text(path.read_text() + '\n[evaluations.ood]\n' + protocol)
    return path


def test_evaluation_overrides_never_change_training_identity(tmp_path):
    base = Job.load(copy_job(tmp_path))
    path = overridden_job(tmp_path, 'level = 2\ncurriculum = "held-out.toml"\n'
                                    'env = { friction = 0.6, gravity_scale = 0.8 }\n')
    job = Job.load(path)
    assert fingerprint(job.training_spec()) == fingerprint(base.training_spec())
    assert job.evaluations['level-1'].spec() == base.evaluations['level-1'].spec()
    assert set(base.evaluations['level-1'].spec()) == {'checkpoint', 'level', 'seed', 'episodes'}
    spec = job.evaluations['ood'].spec()
    assert spec['env'] == {'friction': 0.6, 'gravity_scale': 0.8}
    assert [level['name'] for level in spec['curriculum']['levels']] == ['held-out', 'held-out-two']
    held_out = tmp_path / 'held-out.toml'
    held_out.write_text(HELD_OUT + '# comment\n')
    assert Job.load(path).evaluations['ood'].spec() == spec  # contents, not formatting or path
    held_out.write_text(HELD_OUT.replace('slots = 1', 'slots = 2'))
    assert Job.load(path).evaluations['ood'].spec() != spec


def test_inherited_evaluation_curriculum_stays_relative_to_its_declaring_job(tmp_path):
    root = tmp_path / 'jobs'
    root.mkdir()
    overridden_job(root, 'level = 1\ncurriculum = "held-out.toml"\n')
    (root / 'advanced').mkdir()
    child = root / 'advanced' / 'child.toml'
    child.write_text('extends = "test-job"\nseeds = [1]\n[evaluations.local]\nlevel = 1\ncurriculum = "../held-out.toml"\n')
    job = Job.load(child)
    assert Path(job.evaluations['ood'].curriculum or '') == (root / 'held-out.toml').resolve()
    assert Path(job.evaluations['local'].curriculum or '') == (root / 'held-out.toml').resolve()


@pytest.mark.parametrize('protocol,message', [
    ('level = 1\nmpc = false\n', 'mpc applies only to tdmpc2'),
    ('curriculum = "held-out.toml"\n', 'explicit level'),
    ('level = 3\ncurriculum = "held-out.toml"\n', 'outside this curriculum'),
    ('level = 1\nenv = 3\n', 'env must be a table'),
])
def test_bad_evaluation_overrides(tmp_path, protocol, message):
    with pytest.raises(ValueError, match=message):
        Job.load(overridden_job(tmp_path, protocol))
    with pytest.raises(ValueError, match='mpc must be a boolean'):
        Evaluation(mpc=1)  # pyright: ignore[reportArgumentType]


def test_evaluation_environments_apply_overrides_and_share_compiled_envs(tmp_path):
    from maton.workflow import evaluation_environments
    path = overridden_job(tmp_path, 'level = 2\ncurriculum = "held-out.toml"\n'
                                    'env = { friction = 0.6, gravity_scale = 0.8, randomize_friction = 0.0 }\n')
    path.write_text(path.read_text() + '\n[evaluations.ood-again]\nlevel = 1\ncurriculum = "held-out.toml"\n'
                    'env = { friction = 0.6, gravity_scale = 0.8, randomize_friction = 0.0 }\n')
    job = Job.load(path)
    envs = evaluation_environments(job.config(), job.evaluations)
    assert envs['level-1'].config == job.config().environment().config
    ood = envs['ood']
    assert ood is envs['ood-again']
    assert ood.config.friction == 0.6 and ood.config.scales == (1.0, 1.0, 1.0, 0.8)
    assert [level.name for level in ood.curriculum.levels] == ['held-out', 'held-out-two']
    path.write_text(path.read_text() + '\n[evaluations.blind]\nlevel = 1\nenv = { lidar_count = 3 }\n')
    job = Job.load(path)
    with pytest.raises(ValueError, match='observation or action size'):
        evaluation_environments(job.config(), job.evaluations)


@pytest.mark.parametrize('algorithm', ['ppo', 'sac', 'dreamer', 'tdmpc2'])
def test_v4_jobs_share_env_budget_and_zero_shot_suites(algorithm):
    jobs = Job.runs(f'configs/jobs/biped-{algorithm}-v4.toml')
    reference = Job.load('configs/jobs/biped-ppo-v4.toml', seed=0)
    assert len(jobs) == 3
    for seed, job in enumerate(jobs):
        assert job.settings['seed'] == seed and job.curve is None
        assert job.settings['env'] == reference.settings['env']
        assert job.settings['training']['steps'] == 786_432
        assert job.settings['training']['checkpoint_every'] == 65_536
        trainer = job.config().trainer_config()
        units = trainer.num_envs * getattr(trainer, 'rollout_steps', 1)
        assert 786_432 % units == 0 and 65_536 % trainer.num_envs == 0
        # Seeds 1 and 2 reuse s0's protocols without videos; training identity differs only by seed.
        assert {name: e.spec() for name, e in job.evaluations.items()} == \
            {name: e.spec() for name, e in jobs[0].evaluations.items()}
        assert any(e.render for e in job.evaluations.values()) == (seed == 0)
    evaluations = jobs[0].evaluations
    suites = [f'level-{i}' for i in range(1, 8)] + ['ood-low-friction', 'ood-low-gravity', 'ood-high-gravity',
                                                     'ood-heavy-weak', 'ood-nml-medium', 'ood-nml-wide']
    assert list(evaluations) == suites + ([f'nompc-{name}' for name in suites] if algorithm == 'tdmpc2' else [])
    for name, evaluation in evaluations.items():
        assert (evaluation.checkpoint, evaluation.seed, evaluation.episodes) == ('final', 1000, 20)
        assert all(evaluation.env[f'randomize_{x}'] == 0 for x in ('friction', 'mass', 'strength', 'gravity'))
        assert (evaluation.mpc is False) == name.startswith('nompc-')
    assert evaluations['ood-heavy-weak'].env.items() >= {'mass_scale': 1.25, 'strength_scale': 0.75}.items()
    assert evaluations['ood-nml-wide'].level == 3 and evaluations['ood-nml-wide'].env['terrain_relative_height']
    assert Path(evaluations['ood-nml-wide'].curriculum or '').name == 'no-mans-land-v2.toml'
    if algorithm == 'dreamer':
        trainer = jobs[0].config().trainer_config()
        assert (trainer.train_every, trainer.layers, trainer.blocks) == (32, 3, 8)


def test_v4_evaluation_environments_build_with_matching_shapes():
    from maton.workflow import evaluation_environments
    job = Job.load('configs/jobs/biped-tdmpc2-v4.toml', seed=0)
    envs = evaluation_environments(job.config(), job.evaluations)
    assert envs['ood-low-gravity'].config.gravity_scale == 0.8
    assert envs['ood-nml-wide'] is envs['nompc-ood-nml-wide']
    assert len({id(env) for env in envs.values()}) == 6  # nominal, four physics variants, NML


def test_continual_job_is_ready_to_train_and_evaluate():
    from maton.workflow import evaluation_environments

    job = Job.load('configs/jobs/continual/biped-dreamer.toml')
    assert job.name == 'continual/biped-dreamer-s0' and job.seed == 0
    config = job.config()
    resolved = config.resolved()
    training, trainer = resolved['training'], resolved['dreamer']
    assert resolved['env']['continual'] and training['symmetry'] and trainer['platform'] == 'cuda'
    for value in (training['steps'], training['checkpoint_every'], trainer['train_every']):
        assert value % trainer['num_envs'] == 0
    # Two full cycles of the five regimes.
    curriculum = resolved['curriculum']
    cycle = curriculum['regime_steps'] * trainer['num_envs'] * len(curriculum['levels'])
    assert training['steps'] == 2 * cycle
    # Building raises if any evaluation changes the observation or action size.
    envs = evaluation_environments(config, job.evaluations)
    assert sorted(envs) == sorted(['flat', 'small-blocks', 'stairs', 'shallow-trenches', 'duck',
                                   'low-friction', 'heavy-weak', 'stand-up'])
    assert not any(env.config.continual for env in envs.values())
    assert all(env.config.world_frame_lidar and env.config.linear_velocities for env in envs.values())
    assert envs['stand-up'].config.spawn_pitch == 1.45


def test_continual_training_is_rejected_for_other_trainers(tmp_path):
    path = copy_job(tmp_path)
    path.write_text(path.read_text().replace('[env]', '[env]\ncontinual = true'))
    with pytest.raises(ValueError, match='only by dreamer'):
        Job.load(path).config()
