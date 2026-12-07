import csv
from dataclasses import replace
import json

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from maton.ppo import (PPOConfig, Policy, action, advantages, load_policy, log_probability,
                        make_update, train)
from maton.training import TrainingConfig
from maton.curriculum import CurriculumConfig, Level
from maton.terrain import TerrainConfig


def test_advantages_bootstrap_timeout_but_stop_at_reset():
    advantage, target = advantages(
        jnp.array([[1.], [9.]]), jnp.zeros((2, 1)), jnp.array([[2.], [3.]]),
        jnp.array([[False], [True]]), jnp.array([[True], [False]]), 0.9, 0.95)
    np.testing.assert_allclose(advantage[:, 0], [2.8, 9.])
    np.testing.assert_allclose(target, advantage)


def test_policy_log_probability_is_finite_at_saturation():
    values = log_probability(jnp.zeros((2, 4)), jnp.zeros(4), jnp.full((2, 4), 40.))
    assert np.isfinite(values).all()
    policy = Policy(3, 4, 8, jax.random.PRNGKey(0))
    assert action(policy, jnp.zeros(3)).shape == (4,)
    assert np.all(np.abs(action(policy, jnp.ones(3))) <= 1)


class ToyState(eqx.Module):
    x: jax.Array
    steps: jax.Array
    reward: jax.Array
    terminated: jax.Array
    truncated: jax.Array
    level: jax.Array
    success: jax.Array


class ToyEnv:
    action_size = 1
    curriculum = CurriculumConfig((Level("toy", 1, TerrainConfig()),))

    def reset(self, key, level=0):
        return ToyState(jax.random.uniform(key, (), minval=-0.1, maxval=0.1),
                        jnp.array(0), jnp.array(0.), jnp.array(False), jnp.array(False),
                        jnp.asarray(level), jnp.array(False))

    def observation(self, state):
        return jnp.array([state.x, state.steps / 3])

    def step(self, state, action):
        return ToyState(state.x + action[0] * 0.1, state.steps + 1,
                        1. - (action[0] - 0.5) ** 2, jnp.array(False), state.steps >= 2,
                        state.level, jnp.array(False))


def test_training_updates_and_checkpoint_roundtrip(tmp_path):
    config = PPOConfig(num_envs=2, rollout_steps=4, epochs=1,
                       minibatch_size=4, hidden_size=8)
    training = TrainingConfig(steps=16, checkpoint_every=8)
    result = train(ToyEnv(), config, training, tmp_path, seed=12)
    assert result['steps'] == 16
    assert result['episodes'] >= 2
    assert result['last']['grad_norm'] > 0
    assert np.isfinite(list(result['last'].values())).all()
    loaded = load_policy(tmp_path)
    checkpoint = load_policy(tmp_path / 'checkpoints/step-00000016.eqx')
    np.testing.assert_array_equal(action(loaded, jnp.ones(2)), action(checkpoint, jnp.ones(2)))
    key = jax.random.PRNGKey(12)
    _, _, policy_key = jax.random.split(key, 3)
    initial = Policy(2, 1, 8, policy_key)
    assert not np.array_equal(initial.actor.layers[0].weight, loaded.actor.layers[0].weight)
    assert json.loads((tmp_path / 'policy.json').read_text())['step'] == 16


def test_exact_partial_rollout_budget_and_crossed_checkpoint_thresholds(tmp_path):
    config = PPOConfig(num_envs=2, rollout_steps=4, epochs=1,
                       minibatch_size=4, hidden_size=8)
    result = train(ToyEnv(), config, TrainingConfig(steps=18, checkpoint_every=5), tmp_path)
    assert result['steps'] == 18
    assert result['updates'] == 3
    assert sorted(p.name for p in (tmp_path / 'checkpoints').glob('*.eqx')) == [
        'step-00000008.eqx', 'step-00000016.eqx', 'step-00000018.eqx']
    assert json.loads((tmp_path / 'policy.json').read_text())['training']['steps'] == 18


def test_data_parallel_ppo_resumes_and_handles_a_short_final_minibatch(tmp_path):
    devices = jax.local_device_count()
    if devices < 2:
        pytest.skip('requires multiple JAX devices')
    config = PPOConfig(num_envs=1, rollout_steps=2 * devices, epochs=2,
                       minibatch_size=devices, hidden_size=8, multi_device=False)
    training = TrainingConfig(steps=3 * devices + 1)
    full, resumed = tmp_path / 'full', tmp_path / 'resumed'
    train(ToyEnv(), config, training, full)
    train(ToyEnv(), config, training, resumed, pause=lambda step: step >= 2 * devices)
    result = train(ToyEnv(), replace(config, multi_device=True), training, resumed)
    assert result['complete'] and result['steps'] == training.steps
    np.testing.assert_allclose(action(load_policy(full), jnp.ones(2)),
                               action(load_policy(resumed), jnp.ones(2)), rtol=1e-5, atol=1e-6)


def test_budget_must_fit_parallel_environment_count(tmp_path):
    with pytest.raises(ValueError, match='divisible'):
        train(ToyEnv(), PPOConfig(), TrainingConfig(steps=3), tmp_path)


def test_config_rejects_partial_minibatch():
    with pytest.raises(ValueError, match='divisible'):
        PPOConfig(num_envs=1, rollout_steps=7, minibatch_size=3)


def test_batched_training_advances_only_on_successes(tmp_path):
    flat = TerrainConfig(block_frequency=0, gap_frequency=0)

    class SuccessfulEnv(ToyEnv):
        curriculum = CurriculumConfig((Level("one", 2, flat), Level("two", 2, flat)))

        def step(self, state, action):
            result = super().step(state, action)
            return eqx.tree_at(lambda s: (s.terminated, s.truncated, s.success), result,
                               (jnp.array(True), jnp.array(False), jnp.array(True)))

    config = PPOConfig(num_envs=2, rollout_steps=4, epochs=1, minibatch_size=4, hidden_size=8)
    result = train(SuccessfulEnv(), config, TrainingConfig(steps=8), tmp_path)
    assert result['curriculum']['level'] == 1
    assert result['curriculum']['complete']
    assert load_policy(tmp_path).curriculum_level == 1


def test_training_starts_at_the_configured_level(tmp_path):
    flat = TerrainConfig(block_frequency=0, gap_frequency=0)

    class TwoLevelEnv(ToyEnv):
        curriculum = CurriculumConfig((Level("one", 2, flat), Level("two", 2, flat)))

    config = PPOConfig(num_envs=2, rollout_steps=4, epochs=1, minibatch_size=4, hidden_size=8)
    result = train(TwoLevelEnv(), config, TrainingConfig(steps=8, start_level=2), tmp_path)
    assert result['curriculum']['level'] == 1 and not result['curriculum']['complete']
    with open(tmp_path / 'metrics.csv') as stream:
        assert {row['curriculum_level'] for row in csv.DictReader(stream)} == {'1'}
    with pytest.raises(ValueError, match='outside'):
        train(TwoLevelEnv(), config, TrainingConfig(steps=8, start_level=3), tmp_path / 'beyond')
    with pytest.raises(ValueError, match='start_level'):
        TrainingConfig(start_level=0)


def test_configurable_initial_exploration():
    policy = Policy(3, 4, 8, jax.random.PRNGKey(0), initial_std=0.2)
    np.testing.assert_allclose(jnp.exp(policy.log_std), 0.2)
    with pytest.raises(ValueError, match='initial_std'):
        PPOConfig(initial_std=0.0)


def test_pause_and_resume_matches_uninterrupted_training(tmp_path):
    config = PPOConfig(num_envs=2, rollout_steps=4, epochs=1, minibatch_size=4, hidden_size=8)
    training = TrainingConfig(steps=32, checkpoint_every=16)
    straight = train(ToyEnv(), config, training, tmp_path / "straight", seed=4)
    paused = train(ToyEnv(), config, training, tmp_path / "paused", seed=4, pause=lambda steps: steps >= 8)
    assert not paused["complete"] and paused["steps"] == 8
    resumed = train(ToyEnv(), config, training, tmp_path / "paused", seed=4)
    assert resumed["complete"] and resumed["episodes"] == straight["episodes"]
    np.testing.assert_array_equal(load_policy(tmp_path / "straight").actor.layers[0].weight,
                                  load_policy(tmp_path / "paused").actor.layers[0].weight)
    assert (tmp_path / "paused/metrics.csv").read_text() .count("update") == 1  # one header
    assert len((tmp_path / "paused/metrics.csv").read_text().splitlines()) == 5


def test_continuation_copies_weights_resets_budget_and_resumes_child(tmp_path):
    config = PPOConfig(num_envs=2, rollout_steps=4, epochs=1, minibatch_size=4, hidden_size=8)
    source = tmp_path / 'source'
    train(ToyEnv(), config, TrainingConfig(steps=16), source, seed=4)
    checkpoint = source / 'policy.eqx'
    original = load_policy(checkpoint)
    child = tmp_path / 'child'
    training = TrainingConfig(steps=16, learning_rate=1e-30, checkpoint_every=8)
    first = train(ToyEnv(), config, training, child, seed=99,
                  checkpoint=checkpoint, pause=lambda steps: steps >= 8)
    assert first['steps'] == 8 and not first['complete']
    for before, after in zip(jax.tree.leaves(original), jax.tree.leaves(load_policy(child))):
        np.testing.assert_array_equal(before, after)
    # Resuming uses the child's exact state even if its source checkpoint is unavailable.
    checkpoint.unlink()
    final = train(ToyEnv(), config, training, child, seed=99, checkpoint=checkpoint)
    assert final['steps'] == 16 and final['complete']
    with pytest.raises((ValueError, RuntimeError), match='shape'):
        train(ToyEnv(), PPOConfig(num_envs=2, rollout_steps=4, epochs=1, minibatch_size=4, hidden_size=16),
              training, tmp_path / 'incompatible', checkpoint=source / 'checkpoints/step-00000016.eqx')


def _metrics(path):
    with (path / "metrics.csv").open() as stream:
        return list(csv.DictReader(stream))


def test_metrics_log_each_update_window_across_pause_and_resume(tmp_path):
    config = PPOConfig(num_envs=2, rollout_steps=4, epochs=1, minibatch_size=4, hidden_size=8)
    training = TrainingConfig(steps=32, checkpoint_every=16)
    straight = train(ToyEnv(), config, training, tmp_path / "straight", seed=4)
    train(ToyEnv(), config, training, tmp_path / "paused", seed=4, pause=lambda steps: steps >= 8)
    train(ToyEnv(), config, training, tmp_path / "paused", seed=4)
    rows = _metrics(tmp_path / "straight")
    assert rows == _metrics(tmp_path / "paused")
    counts = [int(row["episodes"]) for row in rows]
    # Three-step episodes on 2 envs x 4 steps: 2 or 4 finish per update, never a running total.
    assert set(counts) <= {2, 4} and sum(counts) == straight["episodes"]
    returns = [float(row["episode_return_mean"]) for row in rows]
    assert len(set(returns)) > 1


def test_huge_critic_targets_do_not_shrink_actor_updates():
    config = PPOConfig(num_envs=2, rollout_steps=4, minibatch_size=8, hidden_size=8)
    policy = Policy(3, 2, 8, jax.random.PRNGKey(0))
    keys = jax.random.split(jax.random.PRNGKey(1), 4)
    observations = jax.random.normal(keys[0], (8, 3))
    raw = jax.random.normal(keys[1], (8, 2))
    old_logprob = log_probability(jax.vmap(policy)(observations)[0], policy.log_std, raw) - 0.05
    targets = jax.random.uniform(keys[2], (8,), minval=-100, maxval=185)
    advantage = jax.random.normal(keys[3], (8,))
    init, update = make_update(config, 3e-4)

    def stepped(scale):
        state, result = init(policy), policy
        for _ in range(3):
            result, state, _ = update(result, state, (observations, raw, old_logprob,
                                                      targets * scale, advantage))
        return result

    def change(result, part):
        return [np.asarray(a - b) for a, b in zip(jax.tree.leaves(eqx.filter(part(result), eqx.is_inexact_array)),
                                                    jax.tree.leaves(eqx.filter(part(policy), eqx.is_inexact_array)))]

    def actor(p):
        return (p.actor, p.log_std)

    normal, huge = stepped(1.0), stepped(1000.0)
    for a, b in zip(change(normal, actor), change(huge, actor)):
        np.testing.assert_allclose(a, b, rtol=1e-6, atol=1e-9)
    assert max(np.abs(a).max() for a in change(normal, actor)) > 1e-4
    assert not all(np.allclose(a, b) for a, b in zip(change(normal, lambda p: p.critic),
                                                      change(huge, lambda p: p.critic)))


class SymmetricToyEnv(ToyEnv):
    action_size = 2

    def step(self, state, action):
        return ToyState(state.x + action[0] * 0.1 - action[1] * 0.05, state.steps + 1,
                        1. - (action[0] - 0.5) ** 2, jnp.array(False), state.steps >= 2,
                        state.level, jnp.array(False))

    def symmetry(self):
        return np.array([1, 0], np.int32), np.array([1, 0], np.int32)


def test_ppo_symmetry_augmentation_and_pause_resume_parity(tmp_path):
    config = PPOConfig(num_envs=2, rollout_steps=4, epochs=1, minibatch_size=4, hidden_size=8)
    with pytest.raises(ValueError, match="mirror-symmetric"):
        train(ToyEnv(), config, TrainingConfig(steps=16, symmetry=True), tmp_path / "bad")

    training_sym = TrainingConfig(steps=16, checkpoint_every=8, symmetry=True)
    training_plain = TrainingConfig(steps=16, checkpoint_every=8, symmetry=False)
    full = tmp_path / "full"
    paused = tmp_path / "paused"
    plain = tmp_path / "plain"
    result = train(SymmetricToyEnv(), config, training_sym, full, seed=3)
    train(SymmetricToyEnv(), config, training_plain, plain, seed=3)
    train(SymmetricToyEnv(), config, training_sym, paused, seed=3, pause=lambda steps: steps >= 8)
    resumed = train(SymmetricToyEnv(), config, training_sym, paused, seed=3)
    assert result["complete"] and resumed["complete"]
    assert np.isfinite(list(result["last"].values())).all()
    probe = jnp.array([0.3, -0.7])
    np.testing.assert_allclose(action(load_policy(full), probe), action(load_policy(paused), probe), atol=1e-6)
    assert not np.allclose(action(load_policy(full), probe), action(load_policy(plain), probe))
