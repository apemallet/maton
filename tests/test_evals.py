from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from maton.curriculum import CurriculumConfig
from maton.jobs import Job, fingerprint
from maton.terrain import FixedTerrain, TerrainConfig, course_boxes, floor_elevation, sample_terrain
from maton.workflow import evaluation_environments


EVALS = Path('configs/evals')
COURSES = ('flat', 'small-blocks', 'stairs', 'gaps', 'stair-gaps', 'shallow-trenches', 'deep-trenches', 'duck')
SHOWCASE_COURSES = (('gauntlet', 30.0), ('limbo-parkour', 24.0), ('sky-bridges', 24.0))


def fixed_course(name: str) -> FixedTerrain:
    terrain = CurriculumConfig.load(EVALS / f'{name}.toml').levels[0].terrain
    assert isinstance(terrain, FixedTerrain)
    return terrain


@pytest.mark.parametrize('name', COURSES)
def test_authored_geometry_is_seed_independent(name):
    curriculum = CurriculumConfig.load(EVALS / f'{name}.toml')
    assert [level.name for level in curriculum.levels] == [name]
    assert CurriculumConfig.from_dict(curriculum.to_dict()) == curriculum
    terrain = fixed_course(name)
    assert terrain.length == 16
    first = sample_terrain(jax.random.key(1), terrain)
    second = sample_terrain(jax.random.key(2), terrain)
    np.testing.assert_array_equal(first, second)
    boxes = np.asarray(course_boxes(first, terrain, -15))
    assert np.all(boxes[:, 0] < boxes[:, 1]) and np.all(boxes[:, 2] < boxes[:, 3])
    floor = boxes[:len(terrain.floor)]
    np.testing.assert_array_equal(floor[:-1, 1], floor[1:, 0])


@pytest.mark.parametrize(('name', 'length'), SHOWCASE_COURSES)
def test_showcase_courses_are_valid_and_longer(name, length):
    curriculum = CurriculumConfig.load(EVALS / f'{name}.toml')
    assert [level.name for level in curriculum.levels] == [name]
    terrain = fixed_course(name)
    assert terrain.length == length
    assert terrain.overhead


def test_head_hitters_showcase_curriculum_is_24m_with_three_levels():
    curriculum = CurriculumConfig.load(Path('configs/curricula/head-hitters-showcase.toml'))
    assert [level.name for level in curriculum.levels] == ['long-limbo', 'long-treacherous', 'extreme-chaos']
    assert all(level.terrain.length == 24.0 for level in curriculum.levels)
    assert curriculum.has_head_hitters


def test_curated_obstacle_sequences():
    gaps = np.asarray(fixed_course('gaps').trenches)
    centres = gaps[:, :2].mean(axis=1)
    np.testing.assert_allclose(np.diff(centres[:4]), 1.5)
    shallow = np.asarray(fixed_course('shallow-trenches').trenches)
    deep = np.asarray(fixed_course('deep-trenches').trenches)
    nml = CurriculumConfig.load(Path('configs/curricula/no-mans-land-v2.toml')).levels[-1].terrain
    assert isinstance(nml, TerrainConfig)
    assert shallow[0, 1] - shallow[0, 0] < 3 < shallow[1, 1] - shallow[1, 0]
    assert deep[0, 1] - deep[0, 0] == pytest.approx(nml.central_gap_width)
    assert deep[1, 1] - deep[1, 0] == pytest.approx(shallow[1, 1] - shallow[1, 0])
    duck = fixed_course('duck')
    first, second = duck.overhead
    assert first[1] < second[0]
    assert all(second[0] < left < right < second[1] for left, right, _ in duck.blocks)


@pytest.mark.parametrize(('name', 'max_platform_width'), [
    ('gaps', 0.65),
    ('stair-gaps', 0.83),
])
def test_late_gaps_and_platforms_stagger_stride(name, max_platform_width):
    terrain = fixed_course(name)
    gaps = np.asarray([gap[:2] for gap in terrain.trenches if gap[0] >= terrain.length / 2])
    assert len(gaps) >= 5
    gap_widths = gaps[:, 1] - gaps[:, 0]
    platform_widths = gaps[1:, 0] - gaps[:-1, 1]
    assert np.all((0.31 <= platform_widths) & (platform_widths <= max_platform_width))
    assert np.ptp(gap_widths) >= 0.10
    assert np.ptp(platform_widths) >= 0.10
    assert np.ptp(np.diff(gaps.mean(axis=1))) >= 0.20


def test_late_stair_gap_platforms_have_room_for_two_treads():
    terrain = fixed_course('stair-gaps')
    gaps = [gap for gap in terrain.trenches if gap[0] >= terrain.length / 2]
    for (_, left, _), (right, _, _) in zip(gaps, gaps[1:]):
        treads = [row for row in terrain.floor if left <= row[0] and row[1] <= right]
        assert len(treads) == 2
        assert all(end - start >= 0.31 for start, end, *_ in treads)
        assert len({height for _, _, _, height, _ in treads if height != 0}) == 2


@pytest.mark.parametrize('spans', [
    {'blocks': ((2, 3, 0.1),), 'trenches': ((2.5, 3.5, 1),)},
    {'steps': ((0.5, 1.5, 0.1),)},
    {'blocks': ((2, 3, 0.2),), 'overhead': ((2, 3, 0.2, 0.4),)},
    {'overhead': ((2, 3, 1.1, 1.0),)},
])
def test_fixed_terrain_rejects_invalid_geometry(spans):
    with pytest.raises(ValueError):
        FixedTerrain(length=8, **spans)


def test_job_uses_fixed_geometry_for_lidar_physics_and_saved_models(tmp_path):
    base = Job.load('configs/jobs/head-hitters/ppo.toml', seed=0)
    root = tmp_path / 'jobs'
    root.mkdir()
    path = root / 'curated.toml'
    path.write_text(
        f'algorithm = "ppo"\nwalker = "{base.reference("walker").resolve()}"\n'
        f'curriculum = "{base.reference("curriculum").resolve()}"\n'
        '[env]\nreset_noise = 0.0\n'
    )
    training = fingerprint(Job.load(path).training_spec())
    with path.open('a') as handle:
        for name in ('duck', 'deep-trenches'):
            course_path = (EVALS / f'{name}.toml').resolve()
            handle.write(f'\n[evaluations.{name}]\nlevel = 1\ncurriculum = "{course_path}"\n')
    job = Job.load(path)
    assert fingerprint(job.training_spec()) == training
    environments = evaluation_environments(job.config(), job.evaluations)

    duck = environments['duck']
    state = jax.jit(duck.reset)(jax.random.key(0))
    cpu = duck.cpu_model(state)
    overhead = cpu.geom('head-hitter0')
    np.testing.assert_allclose(overhead.pos[[0, 2]] - overhead.size[[0, 2]], [2.0, 1.04], atol=1e-6)
    np.testing.assert_allclose(overhead.pos[[0, 2]] + overhead.size[[0, 2]], [6.0, 1.26], atol=1e-6)
    np.testing.assert_allclose(state.data.geom_xpos[:duck._box_count], cpu.geom_pos[:duck._box_count], atol=1e-6)
    assert np.any(np.asarray(duck.lidar(state))[-2:] < 1)
    stepped = jax.jit(duck.step)(state, jnp.zeros(duck.action_size))
    assert np.isfinite(np.asarray(duck.observation(stepped))).all()

    deep = environments['deep-trenches']
    state = jax.jit(deep.reset)(jax.random.key(0))
    data = state.data.replace(qpos=state.data.qpos.at[0].set(3.6))
    assert float(floor_elevation(data.qpos[0], state.terrain, deep.terrain_config)) == pytest.approx(0)
    assert float(deep.height(data, state.terrain, relative=True)) == pytest.approx(11)
