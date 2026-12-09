import dataclasses
from pathlib import Path

import jax
import equinox as eqx
import jax.numpy as jnp
import mujoco
import numpy as np
import pytest

from maton.curriculum import CurriculumConfig, Level
from maton.env import EnvConfig, WalkerEnv
from maton.terrain import TerrainConfig
from maton.walker import WalkerConfig


@pytest.fixture(scope='module')
def env():
    return WalkerEnv(EnvConfig(episode_length=8, reset_noise=0), TerrainConfig(slots=1))


def test_planar_model_senses_and_lidar(env):
    assert env.model.nq == env.model.nv == 7
    assert env.model.nu == 4
    state = jax.jit(env.reset)(jax.random.key(0))
    obs = env.observation(state)
    assert obs.shape == (env.observation_size,)
    assert np.all(np.isfinite(obs))
    assert float(env.lidar(state)[0]) == pytest.approx(1 / env.config.lidar_range, abs=1e-5)
    assert np.all(np.asarray(env.lidar(state)) >= 0)
    assert np.all(np.asarray(env.lidar(state)) <= 1)
    model = env.cpu_model(state)
    data = mujoco.MjData(model)
    data.qpos[:] = np.asarray(state.data.qpos)
    mujoco.mj_forward(model, data)
    np.testing.assert_allclose(data.geom_xpos, state.data.geom_xpos, atol=1e-5)


def test_jitted_rollout_potential_reward_and_timeout(env):
    reset = jax.jit(env.reset)
    step = jax.jit(env.step)
    state = reset(jax.random.key(0))
    for _ in range(8):
        previous_x = float(state.data.qpos[0])
        state = step(state, jnp.zeros(4))
        assert np.all(np.isfinite(env.observation(state)))
        assert float(state.reward) == pytest.approx(float(state.data.qpos[0]) - previous_x, abs=1e-6)
    assert bool(state.truncated)
    assert not bool(state.terminated)
    assert float(state.data.sensordata.sum()) > 0


def test_fall_allows_recovery_and_action_is_clipped(env):
    state = jax.jit(env.reset)(jax.random.key(0))
    state = eqx.tree_at(lambda s: s.data.qpos, state, state.data.qpos.at[1].set(-0.7))
    state = jax.jit(env.step)(state, jnp.full(4, 100))
    assert not bool(state.terminated) and int(state.fallen_steps) == 1
    np.testing.assert_array_equal(state.action, np.ones(4))


def test_staying_fallen_for_the_timeout_ends_the_episode():
    env = WalkerEnv(EnvConfig(reset_noise=0, fall_timeout=0.1, episode_length=100), TerrainConfig(slots=1))
    steps_allowed = round(0.1 / (env.config.timestep * env.config.frame_skip))  # 5 steps of 0.02 s
    state = jax.jit(env.reset)(jax.random.key(0))
    step = jax.jit(env.step)
    lying = state.data.qpos.at[2].set(jnp.pi / 2)  # torso horizontal
    for index in range(steps_allowed):
        state = step(eqx.tree_at(lambda s: s.data.qpos, state, lying), jnp.zeros(4))
        assert bool(state.terminated) == (index == steps_allowed - 1)
    assert not bool(state.success)
    # Getting back up resets the clock.
    upright = step(eqx.tree_at(lambda s: (s.data.qpos, s.fallen_steps), state, (lying.at[2].set(0), jnp.array(3))),
                   jnp.zeros(4))
    assert int(upright.fallen_steps) == 0


def test_position_motor_control_is_neutral_at_targets_and_damped():
    env = WalkerEnv(EnvConfig(control_mode='position'), TerrainConfig(slots=1))
    target = jnp.array([-.3, .65, -.3, .65])
    data = env._data.replace(qpos=env._data.qpos.at[3:].set(target))
    np.testing.assert_allclose(env.motor_control(data, jnp.zeros(4)), 0, atol=1e-6)
    data = data.replace(qvel=data.qvel.at[3:].set(1))
    np.testing.assert_allclose(env.motor_control(data, jnp.zeros(4)), -.1, atol=1e-6)
    np.testing.assert_array_less(np.abs(env.motor_control(data, jnp.ones(4))), 1.00001)


def test_cpu_model_has_correct_collision_bvh_away_from_origin(env):
    state = jax.jit(env.reset)(jax.random.key(0))
    model = env.cpu_model(state)
    data = mujoco.MjData(model)
    data.qpos[0] = env.terrain_config.length - .2
    for _ in range(100):
        mujoco.mj_step(model, data)
    assert 1 + data.qpos[1] > .5
    assert data.ncon > 0


@pytest.mark.parametrize('kwargs', [dict(control_mode='bad'), dict(upright_reward=-1)])
def test_invalid_motor_settings(kwargs):
    with pytest.raises(ValueError):
        EnvConfig(**kwargs)


def test_success_allows_recovered_full_rotation(env):
    state = jax.jit(env.reset)(jax.random.key(0))
    state = eqx.tree_at(lambda s: s.data.qpos, state,
          state.data.qpos.at[0].set(env.terrain_config.length + .01).at[2].set(2 * jnp.pi))
    state = jax.jit(env.step)(state, jnp.zeros(4))
    assert bool(state.success)


def test_fallen_beyond_finish_gets_no_runoff_reward(env):
    state = jax.jit(env.reset)(jax.random.key(0))
    state = eqx.tree_at(lambda s: s.data.qpos, state,
                        state.data.qpos.at[0].set(env.terrain_config.length + 1).at[2].set(jnp.pi / 2))
    state = eqx.tree_at(lambda s: s.data.qvel, state, state.data.qvel.at[0].set(2))
    state = jax.jit(env.step)(state, jnp.zeros(4))
    assert float(state.reward) == pytest.approx(0, abs=1e-6)
    assert not bool(state.success) and bool(state.terminated)


@pytest.mark.parametrize('walker_name', ['biped', 'quadruped', 'biped-continual'])
@pytest.mark.parametrize('linear_velocities', [False, True])
def test_mirror_physics_and_observation_invariance(walker_name, linear_velocities):
    walker = WalkerConfig.load(Path('configs/walkers') / f'{walker_name}.toml')
    perms = walker.mirror_permutations()
    assert perms is not None
    joint_perm = np.asarray(perms[0], dtype=np.int32)
    terrain = TerrainConfig(slots=4, block_frequency=0.4, step_frequency=0.3, gap_frequency=0.0, head_hitter_frequency=0.3)
    curriculum = CurriculumConfig((Level('course', 1, terrain),))
    env = WalkerEnv(EnvConfig(reset_noise=0, episode_length=32, linear_velocities=linear_velocities),
                    curriculum=curriculum, walker=walker)
    sym = env.symmetry()
    assert sym is not None
    obs_perm, act_perm = sym

    rng = np.random.default_rng(7)
    base_state = jax.jit(env.reset)(jax.random.key(11))
    qpos = np.asarray(base_state.data.qpos).copy()
    qvel = np.asarray(base_state.data.qvel).copy()
    qpos[2:] = rng.uniform(-0.3, 0.3, size=len(qpos) - 2)
    qvel[:] = rng.uniform(-0.5, 0.5, size=len(qvel))

    qpos_m = qpos.copy()
    qvel_m = qvel.copy()
    qpos_m[3:] = qpos[3:][joint_perm]
    qvel_m[3:] = qvel[3:][joint_perm]

    state = eqx.tree_at(lambda s: (s.data.qpos, s.data.qvel), base_state, (jnp.asarray(qpos), jnp.asarray(qvel)))
    state_m = eqx.tree_at(lambda s: (s.data.qpos, s.data.qvel), base_state, (jnp.asarray(qpos_m), jnp.asarray(qvel_m)))

    transition = jax.jit(env.transition)
    observe = jax.jit(env.observation)
    for _ in range(10):
        action = rng.uniform(-0.8, 0.8, size=env.action_size).astype(np.float32)
        action_m = action[act_perm]
        state, work = transition(state, jnp.asarray(action))
        state_m, work_m = transition(state_m, jnp.asarray(action_m))
        obs = np.asarray(observe(state))
        obs_m = np.asarray(observe(state_m))
        np.testing.assert_allclose(obs_m, obs[obs_perm], atol=1e-3, rtol=1e-4)
        assert float(state_m.reward) == pytest.approx(float(state.reward), rel=1e-3, abs=1e-4)
        assert float(work_m) == pytest.approx(float(work), rel=1e-3, abs=1e-4)
        assert bool(state_m.terminated) == bool(state.terminated)
        assert bool(state_m.success) == bool(state.success)


def test_capsule_foot_neutral_stance_and_target_endpoints():
    cfg = EnvConfig(control_mode='position', reset_noise=0, finish_reward=25)
    walker = WalkerConfig.load('configs/walkers/biped.toml')
    env = WalkerEnv(cfg, TerrainConfig(slots=1), walker=walker)
    state = jax.jit(env.reset)(jax.random.key(0))
    np.testing.assert_allclose(env.motor_control(state.data, jnp.zeros(4)), 0, atol=1e-6)
    model = env.cpu_model(state)
    data = mujoco.MjData(model)
    for _ in range(2000):
        data.ctrl[:] = np.clip((-30 * data.qpos[3:] - 2 * data.qvel[3:]) / 20, -1, 1)
        mujoco.mj_step(model, data)
    assert 1 + data.qpos[1] > .8
    assert abs(data.qpos[2]) < .1
    terminal = eqx.tree_at(lambda s: s.data.qpos, state,
                         state.data.qpos.at[0].set(env.terrain_config.length + .01))
    terminal = jax.jit(env.step)(terminal, jnp.zeros(4))
    assert bool(terminal.success)
    assert float(terminal.reward) == pytest.approx(25, abs=1e-5)


def test_upright_potential_loses_progress_on_fall_and_restores_on_recovery(env):
    upright_env = WalkerEnv(EnvConfig(progress_mode='upright', progress_scale=10), env.terrain_config)
    data = upright_env._data.replace(qpos=jnp.zeros(7).at[0].set(2))
    assert float(upright_env.potential(data)) == pytest.approx(20)
    fallen = data.replace(qpos=data.qpos.at[1].set(-.7))
    fall_reward = upright_env.potential(fallen) - upright_env.potential(data)
    recover_reward = upright_env.potential(data) - upright_env.potential(fallen)
    assert float(fall_reward) == pytest.approx(-20)
    assert float(recover_reward) == pytest.approx(20)
    assert float(fall_reward + recover_reward) == pytest.approx(0)
    forward = data.replace(qpos=data.qpos.at[0].set(2.5))
    assert float(upright_env.potential(forward)) > float(upright_env.potential(data))
    rolled = data.replace(qpos=data.qpos.at[2].set(2 * jnp.pi))
    assert float(upright_env.potential(rolled)) == pytest.approx(20)


def test_observation_is_fourier_encoded_and_progress_mode_independent_and_step_rewards_telescope(env):
    upright_env = WalkerEnv(EnvConfig(progress_mode='upright', control_cost=0), env.terrain_config)
    state = jax.jit(env.reset)(jax.random.key(0))
    assert env.observation_size == upright_env.observation_size == 20 * 2 + 4 + 9
    assert env.observation(state).shape == (env.observation_size,)
    np.testing.assert_allclose(env.observation(state), upright_env.observation(state))
    wide = WalkerEnv(EnvConfig(angle_harmonics=3), env.terrain_config)
    assert wide.observation_size == 20 * 3 + 4 + 9
    # Pitch wrap-around is invisible to the encoding.
    turned = dataclasses.replace(state, data=state.data.replace(qpos=state.data.qpos.at[2].add(2 * jnp.pi)))
    np.testing.assert_allclose(env.observation(turned)[:4], env.observation(state)[:4], atol=1e-5)
    initial_potential = float(upright_env.potential(state.data))
    total = 0
    step = jax.jit(upright_env.step)
    for _ in range(16):
        state = step(state, jnp.array([.1, -.1, -.1, .1]))
        total += float(state.reward)
    assert total == pytest.approx(float(upright_env.potential(state.data)) - initial_potential, abs=1e-5)


def test_invalid_progress_mode():
    with pytest.raises(ValueError):
        EnvConfig(progress_mode='invalid')


def test_work_integrates_actual_torque_and_velocity_and_shapes_only_reward(env, monkeypatch):
    from mujoco import mjx
    state = jax.jit(env.reset)(jax.random.key(0))
    state = eqx.tree_at(lambda s: s.data.qvel, state, state.data.qvel.at[3:].set(2))

    def physics(model, data):
        return data.replace(qfrc_actuator=data.qfrc_actuator.at[3:].set(3))

    monkeypatch.setattr(mjx, 'step', physics)
    transition = jax.jit(env.transition)
    base, work = transition(state, jnp.zeros(4), 0.0)
    penalized, second_work = transition(state, jnp.zeros(4), 2.0)
    expected = 4 * 3 * 2 * env.config.timestep * env.config.frame_skip
    assert float(work) == pytest.approx(expected)
    assert float(second_work) == pytest.approx(expected)
    assert float(base.reward - penalized.reward) == pytest.approx(2 * expected / env.weight)
    np.testing.assert_array_equal(base.data.qpos, penalized.data.qpos)


def test_physics_randomization_scales_the_episode_model():
    config = EnvConfig(reset_noise=0, randomize_friction=0.3, randomize_mass=0.2,
                       randomize_strength=0.2, randomize_gravity=0.1)
    env = WalkerEnv(config, TerrainConfig(slots=1))
    physics = np.stack([np.asarray(env.reset(jax.random.key(seed)).physics) for seed in range(16)])
    spread = np.array(config.randomization)
    assert np.all(np.abs(physics - 1) <= spread + 1e-6) and np.all(physics.std(0) > 0)
    state = env.reset(jax.random.key(0))
    model = env._model(state.terrain, state.physics)
    friction, mass, strength, gravity = np.asarray(state.physics)
    np.testing.assert_allclose(model.body_mass, env.model.body_mass * mass, rtol=1e-5)
    np.testing.assert_allclose(model.actuator_gear[:, 0], env.model.actuator_gear[:, 0] * strength, rtol=1e-5)
    np.testing.assert_allclose(model.geom_friction[:, 0], env.model.geom_friction[:, 0] * friction, rtol=1e-5)
    np.testing.assert_allclose(model.opt.gravity, env.model.opt.gravity * gravity, rtol=1e-5)
    nominal = WalkerEnv(EnvConfig(reset_noise=0), TerrainConfig(slots=1)).reset(jax.random.key(0))
    np.testing.assert_array_equal(nominal.physics, 1)
    with pytest.raises(ValueError):
        EnvConfig(randomize_mass=1.0)


def test_height_is_measured_from_the_stepped_base_floor():
    terrain = TerrainConfig(slots=2, spacing=1.0, start_length=1.0, block_frequency=0, gap_frequency=0)
    env = WalkerEnv(EnvConfig(reset_noise=0), terrain)
    state = env.reset(jax.random.key(0))
    lowered = state.terrain.at[:, 0].set(jnp.array([-0.35, 0.2]))
    for x, floor in [(0.5, 0.0), (1.5, -0.35), (2.5, 0.2), (3.5, 0.2)]:
        data = state.data.replace(qpos=state.data.qpos.at[0].set(x))
        assert float(env.height(data, lowered)) == pytest.approx(env.walker.spawn_height - floor, abs=1e-5)


def test_efficiency_penalty_uses_the_episode_weight(env, monkeypatch):
    from mujoco import mjx
    state = jax.jit(env.reset)(jax.random.key(0))
    state = eqx.tree_at(lambda s: (s.data.qvel, s.physics), state,
                        (state.data.qvel.at[3:].set(2), jnp.array([1.0, 1.2, 0.9, 1.05])))
    monkeypatch.setattr(mjx, 'step', lambda model, data: data.replace(qfrc_actuator=data.qfrc_actuator.at[3:].set(3)))
    transition = jax.jit(env.transition)
    (base, work), (penalized, _) = transition(state, jnp.zeros(4), 0.0), transition(state, jnp.zeros(4), 2.0)
    assert float(base.reward - penalized.reward) == pytest.approx(2 * float(work) / (env.weight * 1.2 * 1.05), rel=1e-5)


def test_cpu_model_applies_the_episode_physics():
    config = EnvConfig(reset_noise=0, randomize_friction=0.3, randomize_mass=0.2,
                       randomize_strength=0.2, randomize_gravity=0.1)
    env = WalkerEnv(config, TerrainConfig(slots=1))
    state = env.reset(jax.random.key(3))
    friction, mass, strength, gravity = np.asarray(state.physics)
    nominal, model = env.model, env.cpu_model(state)
    np.testing.assert_allclose(model.geom_friction[:, 0], nominal.geom_friction[:, 0] * friction, rtol=1e-6)
    np.testing.assert_allclose(model.body_mass, nominal.body_mass * mass, rtol=1e-6)
    np.testing.assert_allclose(model.body_inertia, nominal.body_inertia * mass, rtol=1e-6)
    np.testing.assert_allclose(model.actuator_gear[:, 0], nominal.actuator_gear[:, 0] * strength, rtol=1e-6)
    np.testing.assert_allclose(model.opt.gravity, nominal.opt.gravity * gravity, rtol=1e-6)


def test_potential_is_continuous_across_pit_edges_with_terrain_relative_height():
    from maton.terrain import rectangles
    env = WalkerEnv(EnvConfig(reset_noise=0, progress_mode='upright', progress_scale=20.0,
                              terrain_relative_height=True),
                    TerrainConfig(slots=5, spacing=1.25, start_length=1.0, run_out=1.0, block_frequency=0, gap_frequency=0,
                                  central_gap_width=0.85, central_gap_depth=0.8))
    state = env.reset(jax.random.key(0))
    rect = np.asarray(rectangles(state.terrain, env.terrain_config))
    pit = rect[np.argmin(rect[:, 2])]
    assert pit[2] == pytest.approx(-0.8)
    potential = jax.jit(env.potential)
    for edge in pit[:2]:
        for z in (0.0, -0.8):  # standing at ground level, or on the pit floor
            values = [float(potential(state.data.replace(qpos=state.data.qpos.at[0].set(edge + dx).at[1].set(z)),
                                      state.terrain)) for dx in (-1e-3, 1e-3)]
            assert abs(values[1] - values[0]) < 20.0 * 2e-3 + 1e-4
    # Height checks still use the surface underneath: standing on the pit floor is upright.
    inside = state.data.replace(qpos=state.data.qpos.at[0].set(pit[:2].mean()).at[1].set(-0.8))
    assert float(env.height(inside, state.terrain)) == pytest.approx(env.walker.spawn_height)


def test_fixed_physics_scales_multiply_the_randomized_ones():
    env = WalkerEnv(EnvConfig(reset_noise=0, mass_scale=1.25, strength_scale=0.75, gravity_scale=0.8),
                    TerrainConfig(slots=1))
    np.testing.assert_allclose(env.reset(jax.random.key(0)).physics, [1.0, 1.25, 0.75, 0.8], rtol=1e-6)
    with pytest.raises(ValueError, match='gravity_scale'):
        EnvConfig(gravity_scale=0.0)


def test_head_hitters_are_visible_and_penalize_side_and_torso_contacts():
    flat = TerrainConfig(slots=1, spacing=1, start_length=1, jitter=False,
                         block_frequency=0, gap_frequency=0, block_width=(0.35, 0.35))
    ground = dataclasses.replace(flat, block_frequency=1, block_height=0.2)
    overhead = dataclasses.replace(flat, head_hitter_frequency=1, head_hitter_clearance=(1, 1))
    curriculum = CurriculumConfig((Level('flat', 1, flat), Level('ground-block', 1, ground),
                                   Level('head-hitter', 1, overhead)), pain_penalty=0.5)
    env = WalkerEnv(EnvConfig(reset_noise=0, control_cost=0, timestep=0.005, frame_skip=2,
                              fall_penalty=5, upright_reward=0.5),
                    curriculum=curriculum, walker=WalkerConfig.load(Path('configs/walkers/biped.toml')))
    reset, step = jax.jit(env.reset), jax.jit(env.step)
    flat_state, ground_state, overhead_state = (reset(jax.random.key(0), level) for level in range(3))

    assert flat_state.terrain.shape == overhead_state.terrain.shape
    assert np.any(np.asarray(env.lidar(overhead_state)) < np.asarray(env.lidar(flat_state)))
    cpu = env.cpu_model(overhead_state)
    assert env.cpu_model(flat_state).ngeom + 1 == cpu.ngeom
    suspended = cpu.geom('head-hitter0')
    np.testing.assert_allclose(suspended.pos - suspended.size, [1.325, -0.6, 1.0], atol=1e-6)
    # Its footprint is still walkable ground for height checks.
    assert float(env.height(overhead_state.data.replace(qpos=overhead_state.data.qpos.at[0].set(1.5)),
                            overhead_state.terrain, relative=True)) == pytest.approx(1.0)

    def reward_delta(state, x, z):
        pose = state.data.qpos.at[:2].set(jnp.array([x, z]))
        state = eqx.tree_at(lambda s: s.data.qpos, state, pose)
        result = step(state, jnp.zeros(env.action_size))
        progress = env.potential(result.data, result.terrain) - env.potential(state.data, state.terrain)
        upright_bonus = 0.005 * env.posture_score(result.data, result.terrain)
        return float(result.reward - progress - upright_bonus)

    block_top = float(ground_state.terrain[0, 1])
    assert reward_delta(ground_state, 1.5, block_top - 0.08) == pytest.approx(0, abs=1e-6)  # soles
    assert reward_delta(ground_state, 1.18, block_top - 0.16) == pytest.approx(-0.5)  # toes
    assert reward_delta(overhead_state, 1.5, 0) == pytest.approx(-0.5)  # torso
    assert reward_delta(flat_state, 0, -0.7) == pytest.approx(-0.05)  # one fallen action


def continual_curriculum(**kwargs):
    flat = TerrainConfig(slots=6, spacing=1.0, block_frequency=0, gap_frequency=0)
    rough = dataclasses.replace(flat, block_frequency=1.0, block_height=0.1)
    return CurriculumConfig((Level('flat', 1, flat), Level('slippery-blocks', 1, rough, friction_scale=0.5)), **kwargs)


@pytest.fixture(scope='module')
def lifetime():
    config = EnvConfig(continual=True, reset_noise=0, progress_scale=10, control_cost=0, fall_penalty=5,
                       terrain_relative_height=True, fall_timeout=0.1, episode_length=3)
    env = WalkerEnv(config, curriculum=continual_curriculum())
    return env, jax.jit(env.reset), jax.jit(env.step)


def at(state, x, velocity=0.0):
    return eqx.tree_at(lambda s: (s.data.qpos, s.data.qvel), state,
                       (state.data.qpos.at[0].set(x), state.data.qvel.at[0].set(velocity)))


def test_scrolling_is_invisible_to_reward_and_observation(lifetime):
    env, reset, step = lifetime
    start = at(reset(jax.random.key(0), 1), 0.99, velocity=1.0)
    state = step(start, jnp.zeros(4))
    assert 0 <= float(state.data.qpos[0]) < 0.1  # shifted back by one slot
    travelled = float(state.data.qpos[0]) + 1.0 - 0.99
    assert float(state.dx) == pytest.approx(travelled, abs=1e-6)
    assert float(state.reward) == pytest.approx(10 * travelled, abs=1e-5)  # no spike
    np.testing.assert_array_equal(state.terrain[:-1], start.terrain[1:])
    assert not np.array_equal(state.rng_data, start.rng_data)
    # The same instant in the old coordinates looks identical to the policy.
    unshifted = dataclasses.replace(state, terrain=start.terrain,
                                    data=state.data.replace(qpos=state.data.qpos.at[0].add(1.0)))
    np.testing.assert_allclose(env.observation(state), env.observation(unshifted), atol=1e-5)


def test_a_continual_lifetime_never_ends(lifetime):
    env, reset, step = lifetime
    state = reset(jax.random.key(0))
    lying = state.data.qpos.at[2].set(jnp.pi / 2)
    for _ in range(8):  # far past fall_timeout and episode_length
        state = step(eqx.tree_at(lambda s: s.data.qpos, state, lying), jnp.zeros(4))
        assert not bool(state.done) and not bool(state.success) and bool(state.fallen)
    assert int(state.steps) == 8 and int(state.fallen_steps) == 8


def test_backstop_wall_is_not_mistaken_for_the_floor(lifetime):
    env, reset, step = lifetime
    state = reset(jax.random.key(0))
    for x in (-2.0, -2.01, -1.99):
        pressed = at(state, x)
        assert float(env.height(pressed.data, pressed.terrain)) == pytest.approx(env.walker.spawn_height)
        assert not bool(env.is_fallen(pressed.data, pressed.terrain))


def test_numerical_failure_keeps_the_lifetime_going_from_a_finite_state(lifetime):
    env, reset, step = lifetime
    state = step(at(reset(jax.random.key(0)), 0.0, velocity=jnp.nan), jnp.zeros(4))
    assert not bool(state.done)
    assert float(state.dx) == 0 and float(state.reward) == -1
    assert np.isfinite(state.data.qpos).all() and np.isfinite(state.data.qvel).all()
    assert np.isfinite(env.observation(step(state, jnp.zeros(4)))).all()


def test_regimes_cycle_with_ramped_physics_and_kept_randomization():
    env = WalkerEnv(EnvConfig(continual=True, reset_noise=0, physics_ramp_steps=2, randomize_mass=0.2),
                    curriculum=continual_curriculum(regime_steps=4))
    state = jax.jit(env.reset)(jax.random.key(1))
    noise = float(state.physics_noise[1])
    assert noise != pytest.approx(1.0)
    step = jax.jit(env.step)
    levels, friction = [], []
    for _ in range(10):
        state = step(state, jnp.zeros(4))
        levels.append(int(state.level))
        friction.append(float(state.physics[0]))
        assert float(state.physics[1]) == pytest.approx(noise)
    assert levels == [0, 0, 0, 1, 1, 1, 1, 0, 0, 0]
    np.testing.assert_allclose(friction, [1, 1, 1, .75, .5, .5, .5, .75, 1, 1], atol=1e-6)


def test_level_physics_scales_apply_from_reset():
    env = WalkerEnv(EnvConfig(reset_noise=0), curriculum=continual_curriculum())
    np.testing.assert_allclose(env.reset(jax.random.key(0), 1).physics, [0.5, 1, 1, 1])
    with pytest.raises(ValueError, match='physics scales'):
        Level('bad', 1, TerrainConfig(), mass_scale=0.0)


@pytest.mark.parametrize('kwargs,message', [
    (dict(progress_mode='upright'), 'distance'),
    (dict(upright_reward=0.5), 'upright_reward'),
    (dict(finish_reward=1.0), 'finish_reward'),
    (dict(physics_ramp_steps=0), 'physics_ramp_steps'),
    (dict(spawn_pitch=float('nan')), 'spawn_pitch'),
])
def test_invalid_continual_settings(kwargs, message):
    with pytest.raises(ValueError, match=message):
        EnvConfig(continual=True, **kwargs)


def test_continual_needs_a_wide_enough_sampled_window():
    from maton.terrain import FixedTerrain
    for terrain in (TerrainConfig(slots=5, spacing=1.0), FixedTerrain(16.0)):
        with pytest.raises(ValueError, match='continual'):
            WalkerEnv(EnvConfig(continual=True), terrain)


def test_linear_velocities_replace_fourier_rates(env):
    linear = WalkerEnv(EnvConfig(linear_velocities=True, reset_noise=0), env.terrain_config)
    assert linear.observation_size == 5 * 5 + 2 + linear.model.nsensordata + 9
    state = linear.reset(jax.random.key(0))
    state = eqx.tree_at(lambda s: s.data.qvel, state, state.data.qvel.at[2:].set(jnp.array([-30, -5, 0, 5, 30.])))
    np.testing.assert_allclose(linear.observation(state)[20:25], [-2, -.5, 0, .5, 2], atol=1e-6)


@pytest.mark.parametrize('world_frame', [True, False])
def test_world_frame_lidar_ignores_torso_pitch(env, world_frame):
    sensing = WalkerEnv(EnvConfig(reset_noise=0, world_frame_lidar=world_frame, lidar_count=13), env.terrain_config)
    state = sensing.reset(jax.random.key(0))
    leaning = eqx.tree_at(lambda s: s.data.qpos, state, state.data.qpos.at[2].set(0.3))
    assert np.allclose(sensing.lidar(state), sensing.lidar(leaning)) == world_frame


def test_prone_continual_walker_steps_without_blowing_up():
    walker = WalkerConfig.load(Path('configs/walkers/biped-continual.toml'))
    env = WalkerEnv(EnvConfig(continual=True, control_mode='position', frame_skip=4, spawn_pitch=1.45, reset_noise=0),
                    curriculum=continual_curriculum(), walker=walker)
    state = jax.jit(env.reset)(jax.random.key(0))
    assert float(state.data.qpos[2]) == pytest.approx(1.45) and bool(state.fallen)
    step = jax.jit(env.step)
    rng = np.random.default_rng(0)
    for _ in range(60):
        state = step(state, jnp.asarray(rng.uniform(-1, 1, 4), jnp.float32))
        assert not (float(state.reward) == -1 and float(state.dx) == 0)  # the numerical guard never fired
        assert np.isfinite(env.observation(state)).all()
