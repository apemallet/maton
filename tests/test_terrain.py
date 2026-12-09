from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from maton.curriculum import CurriculumConfig
from maton.terrain import (BEYOND_FINISH, TerrainConfig, course_boxes, floor_elevation, rectangle_count, rectangles,
                           sample_slot, sample_sliding_terrain, sample_terrain, sliding_floor_elevation,
                           sliding_rectangles)


def test_seed_reproducibility_and_gap_geometry():
    cfg = TerrainConfig(slots=4, block_frequency=0, gap_frequency=1)
    terrain = sample_terrain(jax.random.key(3), cfg)
    np.testing.assert_array_equal(terrain, sample_terrain(jax.random.key(3), cfg))
    assert terrain.shape == (4, 4)
    assert np.all(np.asarray(terrain[:, 1]) < 0)
    rect = np.asarray(rectangles(terrain, cfg))
    np.testing.assert_allclose(rect[1::3, 2], 0)
    np.testing.assert_allclose(rect[2::3, 2], terrain[:, 1])
    np.testing.assert_allclose(rect[:-1, 1], rect[1:, 0], atol=1e-6)
    assert len(rect) == rectangle_count(cfg)
    # Clear run-out floor before the finish line, and floor beyond it.
    assert rect[-1, 0] == pytest.approx(cfg.length - cfg.run_out)
    assert rect[-1, 1] == pytest.approx(cfg.length + BEYOND_FINISH)
    assert rect[-1, 2] == 0


def test_widths_are_sampled_from_ranges_and_jitter_stays_inside_the_slot():
    cfg = TerrainConfig(slots=64, spacing=1.0, block_frequency=0.5, gap_frequency=0.5,
                        block_width=(0.2, 0.3), gap_width=(0.4, 0.6), jitter_margin=0.1)
    terrain = np.asarray(sample_terrain(jax.random.key(0), cfg))
    block, gap = terrain[:, 1] > 0, terrain[:, 1] < 0
    assert block.any() and gap.any()
    assert np.all((terrain[block, 2] >= 0.2) & (terrain[block, 2] <= 0.3))
    assert np.all((terrain[gap, 2] >= 0.4) & (terrain[gap, 2] <= 0.6))
    assert np.ptp(terrain[:, 3]) > 0.2  # obstacles are not all centred
    # Each obstacle keeps at least the margin of floor at its slot edges.
    rect = np.asarray(rectangles(jnp.asarray(terrain), cfg))
    assert np.all(rect[1:-1:3, 1] - rect[1:-1:3, 0] >= 0.1 - 1e-5)
    assert np.all(rect[3:-1:3, 1] - rect[3:-1:3, 0] >= 0.1 - 1e-5)
    centred = np.asarray(sample_terrain(jax.random.key(0), TerrainConfig(jitter=False)))
    np.testing.assert_array_equal(centred[:, 3], 0)


def test_full_slot_gaps_merge_into_one_trench():
    cfg = TerrainConfig(slots=3, spacing=1.0, block_frequency=0, gap_frequency=1, gap_width=(1.0, 1.0))
    rect = np.asarray(rectangles(sample_terrain(jax.random.key(1), cfg), cfg))
    surface = rect[1:-1][rect[1:-1, 1] - rect[1:-1, 0] > 1e-6]
    assert np.all(surface[:, 2] < 0) and surface[0, 0] == pytest.approx(cfg.start_length)
    assert surface[-1, 1] == pytest.approx(cfg.start_length + 3.0)


def test_blocks_are_bounded_and_flat_course_is_flat():
    cfg = TerrainConfig(block_frequency=1, gap_frequency=0)
    terrain = sample_terrain(jax.random.key(2), cfg)
    assert np.all(np.asarray(terrain[:, 1]) >= cfg.block_height / 2)
    assert np.all(np.asarray(terrain[:, 1]) <= cfg.block_height)
    cfg = TerrainConfig(block_frequency=0, gap_frequency=0)
    assert np.all(np.asarray(sample_terrain(jax.random.key(2), cfg)[:, :2]) == 0)


def test_steps_raise_and_lower_whole_sections_within_range():
    cfg = TerrainConfig(slots=200, block_frequency=0, gap_frequency=0, step_frequency=0.6,
                        step_height=(0.1, 0.2), elevation=(-0.35, 0.3))
    terrain = np.asarray(sample_terrain(jax.random.key(4), cfg))
    elevation = terrain[:, 0]
    assert np.all((elevation >= -0.35 - 1e-6) & (elevation <= 0.3 + 1e-6))
    assert elevation.min() < -0.1 and elevation.max() > 0.1  # lasting drops and plateaus
    change = np.abs(np.diff(np.concatenate(([0.0], elevation))))
    changed = change > 1e-6
    assert 0.4 < changed.mean() < 0.8
    assert np.all(change[changed] <= 0.2 + 1e-5)
    rect = np.asarray(rectangles(jnp.asarray(terrain), cfg))
    np.testing.assert_allclose(rect[1:-1:3, 2], elevation, atol=1e-6)
    assert rect[-1, 2] == pytest.approx(elevation[-1])  # run-out continues the last section
    x = jnp.asarray([0.5, cfg.start_length + 0.5, cfg.length + 1])
    np.testing.assert_allclose(floor_elevation(x, jnp.asarray(terrain), cfg), [0, elevation[0], elevation[-1]], atol=1e-6)


@pytest.mark.parametrize('kwargs', [dict(gap_frequency=0.9), dict(block_width=2), dict(gap_height=-1),
                                    dict(gap_height=float('inf')), dict(slots=0), dict(run_out=-1),
                                    dict(gap_width=(0.5, 0.2)), dict(elevation=(0.1, 0.3)),
                                    dict(step_frequency=0.5, step_height=(0.1, 0.5), elevation=(0, 0.3)),
                                    dict(jitter_margin=1.0)])
def test_invalid_terrain(kwargs):
    with pytest.raises(ValueError):
        TerrainConfig(**kwargs)


def walker_terrains() -> dict[str, TerrainConfig]:
    levels = CurriculumConfig.load(Path('configs/curricula/walker.toml')).levels
    terrains = {}
    for level in levels:
        assert isinstance(level.terrain, TerrainConfig)
        terrains[level.name] = level.terrain
    return terrains


def test_walker_curriculum_holes_are_wider_than_a_foot_and_has_a_step_level():
    foot = 0.16 + 2 * 0.075  # biped foot capsule length
    terrains = walker_terrains()
    for name, terrain in terrains.items():
        if terrain.gap_frequency:
            assert terrain.gap_width[0] > foot, name
    steps = [terrain for terrain in terrains.values() if terrain.step_frequency]
    assert steps and steps[0].gap_frequency == steps[0].block_frequency == 0
    assert all(terrain.elevation[0] < 0 for terrain in steps)


def test_no_mans_land_has_exactly_one_recoverable_central_hole():
    course = CurriculumConfig.load(Path('configs/curricula/no-mans-land.toml'))
    assert len(course.levels) == 2
    assert course.levels[0].terrain == course.levels[1].terrain
    assert [level.efficiency_penalty for level in course.levels] == [0.0, 2.0]
    config = course.levels[0].terrain
    assert isinstance(config, TerrainConfig)
    for seed in range(16):
        terrain = np.asarray(sample_terrain(jax.random.key(seed), config))
        assert np.count_nonzero(terrain[:, 1] < 0) == 1
        middle = config.slots // 2
        np.testing.assert_allclose(terrain[middle], [0, -0.8, 0.85, 0])
        rect = np.asarray(rectangles(jnp.asarray(terrain), config))
        hole = rect[2 + 3 * middle]
        assert (hole[0] + hole[1]) / 2 == pytest.approx(config.length / 2)
        assert hole[1] - hole[0] == pytest.approx(0.85)
        assert hole[2] == pytest.approx(-0.8)
        np.testing.assert_allclose(rect[:-1, 1], rect[1:, 0], atol=1e-6)


@pytest.mark.parametrize('kwargs', [dict(central_gap_width=0.8), dict(central_gap_depth=0.8),
                                    dict(central_gap_width=2, central_gap_depth=0.8),
                                    dict(central_gap_width=0.8, central_gap_depth=0.8, slots=4),
                                    dict(central_gap_width=float('nan'))])
def test_invalid_central_holes(kwargs):
    with pytest.raises(ValueError):
        TerrainConfig(**kwargs)


def test_block_levels_rarely_produce_flat_courses():
    for name, terrain in walker_terrains().items():
        if terrain.block_frequency and not terrain.gap_frequency:
            flat = (1 - terrain.block_frequency) ** terrain.slots
            assert flat < 0.05, name
            assert terrain.block_height >= 0.1, name  # at least 5 cm after 50-100% scaling


def test_sliding_window_starts_flat_between_a_wall_and_a_run_out():
    config = TerrainConfig(slots=8, spacing=1.0, block_frequency=0.4, step_frequency=0.8,
                           step_height=(0.05, 0.12), elevation=(-0.3, 0.3))
    terrain = sample_sliding_terrain(jax.random.key(0), config)
    assert terrain.shape == (8, 4)
    np.testing.assert_array_equal(terrain[:3, :2], 0)
    rect = np.asarray(sliding_rectangles(terrain, config))
    assert rect.shape == (rectangle_count(config), 3)
    np.testing.assert_allclose(rect[0], [-2.5, -2.0, 3.0])
    np.testing.assert_allclose(rect[:-1, 1], rect[1:, 0], atol=1e-6)  # contiguous
    np.testing.assert_allclose(rect[2:-1:3, 2], terrain[:, 0] + terrain[:, 1], atol=1e-6)
    np.testing.assert_allclose(rect[-1], [6.0, 6.0 + BEYOND_FINISH, terrain[-1, 0]], atol=1e-6)
    for x, slot in ((-3.0, 0), (-1.5, 0), (1.5, 3), (9.0, 7)):
        assert float(sliding_floor_elevation(x, terrain, config)) == pytest.approx(float(terrain[slot, 0]))
    assert course_boxes(terrain, config, -1.0, sliding=True).shape == (rectangle_count(config), 4)


@pytest.mark.parametrize('previous', [-0.3, 0.0, 0.25, -0.6])
def test_new_slots_continue_the_floor_without_cliffs(previous):
    steps = TerrainConfig(step_frequency=1.0, step_height=(0.05, 0.12), elevation=(0.0, 0.3))
    flat = TerrainConfig(step_frequency=0.0)
    for seed in range(8):
        slot = sample_slot(jax.random.key(seed), steps, previous)
        assert slot.shape == (4,)
        assert abs(float(slot[0]) - previous) <= 0.12 + 1e-6
        assert float(sample_slot(jax.random.key(seed), flat, previous)[0]) == pytest.approx(previous)
    assert sample_slot(jax.random.key(0), flat, 0.0, head_hitters=True).shape == (6,)
