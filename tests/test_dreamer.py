from pathlib import Path
import types

import numpy as np
import pytest
import jax
import jax.numpy as jnp
from typing import NamedTuple

from maton import dreamer
from maton.dreamer import DreamerConfig, _JaxCompat, _observation, agent_config
from maton.training import TrainingConfig
from maton.curriculum import CurriculumConfig, Level
from maton.terrain import TerrainConfig

TINY = dict(layers=1, blocks=4)  # fast test networks


def test_config_validation():
    for kwargs in ({"batch_length": 1}, {"hidden": 31}, {"optimizer_warmup": -1}, {"learning_rate": 0.0}, {"learning_rate": float("inf")}, {"policy_minstd": 0}, {"policy_maxstd": float("nan")}, {"policy_minstd": 0.5, "policy_maxstd": 0.1},
                   {"layers": 0}, {"blocks": 0}, {"blocks": 3}, {"deter": 64, "hidden": 36, "blocks": 8}):
        with pytest.raises(ValueError):
            DreamerConfig(**kwargs)


def test_small_upstream_config(tmp_path: Path):
    cfg = agent_config(DreamerConfig(), TrainingConfig(learning_rate=0.0002), tmp_path, 3)
    assert cfg.dyn.rssm.deter == 64
    assert cfg.rewhead.units == 32
    assert cfg.replay_context == 0
    assert cfg.jax.transfer_guard is False
    assert cfg.opt.lr == 0.0002
    narrow = agent_config(DreamerConfig(policy_minstd=0.1, policy_maxstd=0.3, optimizer_warmup=1000), TrainingConfig(), tmp_path, 0)
    assert narrow.policy.minstd == 0.1
    assert narrow.policy.maxstd == 0.3
    assert narrow.opt.warmup == 1000
    assert narrow.opt.lr == 0.0001
    own = agent_config(DreamerConfig(learning_rate=0.00004), TrainingConfig(learning_rate=0.0003), tmp_path, 0)
    assert own.opt.lr == 0.00004


def test_layers_and_blocks_reach_the_upstream_agent(tmp_path: Path):
    default = agent_config(DreamerConfig(), TrainingConfig(), tmp_path, 0)
    assert default.dyn.rssm.blocks == 8
    assert [default.enc.simple.layers, default.dec.simple.layers, default.policy.layers, default.value.layers] == [3] * 4
    small = agent_config(DreamerConfig(layers=1, blocks=4), TrainingConfig(), tmp_path, 0)
    assert small.dyn.rssm.blocks == 4 and small.policy.layers == small.enc.simple.layers == 1


def test_observation_boundary_semantics():
    obs = _observation([1, 2], reward=0.5, last=True, terminal=False)
    assert obs["vector"].dtype == np.float32
    assert obs["reward"].shape == ()
    assert obs["is_last"] and not obs["is_terminal"]


def test_legacy_jit_adapter():
    fn = _JaxCompat.jit(lambda x: x + 1, None, None, (), None, ())
    assert int(fn(2)) == 3


def fake_runtime(monkeypatch):
    elements, embodied, _ = dreamer._runtime()

    class Agent:
        def __init__(self, obs_space, act_space, config):
            assert act_space['action'].shape == (2,)
            self.config = config
            self.n_actions = types.SimpleNamespace(value=0)

        def init_train(self, size):
            return None

        def init_policy(self, size):
            return None

        def stream(self, stream):
            return stream

        def policy(self, carry, obs, mode):
            return carry, {'action': np.zeros((len(obs['vector']), 2), np.float32)}, {}

        def train(self, carry, batch):
            return carry, {}, {'loss': np.array(1.)}

        def save(self):
            return {'params': {'weight': np.zeros(1)}}

        def load(self, state):
            self.loaded = state

    class State(NamedTuple):
        steps: object
        reward: object
        done: object
        terminated: object
        level: object
        success: object

    class Env:
        action_size = 2
        flat = TerrainConfig(block_frequency=0, gap_frequency=0)
        curriculum = CurriculumConfig((Level("one", 2, flat), Level("two", 2, flat)))

        def reset(self, key, level=0):
            return State(jnp.array(0), jnp.array(0.), jnp.array(False), jnp.array(False),
                         jnp.asarray(level), jnp.array(False))

        def observation(self, state):
            return jnp.array([state.steps], dtype=jnp.float32)

        def step(self, state, action):
            return State(state.steps + 1, jnp.array(1.), state.steps >= 1, jnp.array(False),
                         state.level, state.steps >= 1)

    monkeypatch.setattr(dreamer, '_runtime', lambda: (elements, embodied, Agent))
    return Env


def test_budget_and_checkpoint_units_exclude_episode_reset_bookkeeping(tmp_path, monkeypatch):
    elements, embodied, _ = dreamer._runtime()

    class Agent:
        def __init__(self, obs_space, act_space, config):
            assert act_space['action'].shape == (2,)
            self.config = config

        def init_train(self, size):
            return None

        def init_policy(self, size):
            return None

        def stream(self, stream):
            return stream

        def policy(self, carry, obs, mode):
            return carry, {'action': np.zeros((1, 2), np.float32)}, {}

        def train(self, carry, batch):
            return carry, {}, {'loss': np.array(1.)}

        def save(self):
            return {'params': {'weight': np.zeros(1)}}

    class State(NamedTuple):
        steps: object
        reward: object
        done: object
        terminated: object
        level: object
        success: object

    class Env:
        action_size = 2
        flat = TerrainConfig(block_frequency=0, gap_frequency=0)
        curriculum = CurriculumConfig((Level("one", 2, flat), Level("two", 2, flat)))

        def reset(self, key, level=0):
            return State(jnp.array(0), jnp.array(0.), jnp.array(False), jnp.array(False),
                         jnp.asarray(level), jnp.array(False))

        def observation(self, state):
            return jnp.array([state.steps], dtype=jnp.float32)

        def step(self, state, action):
            return State(state.steps + 1, jnp.array(1.), state.steps >= 1, jnp.array(False),
                         state.level, state.steps >= 1)

    monkeypatch.setattr(dreamer, '_runtime', lambda: (elements, embodied, Agent))
    result = dreamer.train(Env(), DreamerConfig(**TINY, batch_length=2, train_every=2),
                           TrainingConfig(steps=8, checkpoint_every=3), tmp_path)
    assert result['steps'] == 8
    assert result['episodes'] == 4
    assert result['updates'] == 4
    assert result['last']['episode_return'] == 2.0 and result['last']['step'] == 8
    assert result['curriculum']['complete']
    assert result['curriculum']['level'] == 1
    assert sorted(p.name for p in tmp_path.glob('dreamer-*.pkl')) == [
        'dreamer-00000003.pkl', 'dreamer-00000006.pkl']
    import pickle
    with (tmp_path / 'dreamer.pkl').open('rb') as handle:
        payload = pickle.load(handle)
    assert payload['action_size'] == 2
    assert payload['step'] == 8
    assert payload['training']['checkpoint_every'] == 3
    assert payload['curriculum']['level'] == 1


def test_evaluation_uses_policy_prediction(monkeypatch):
    from types import SimpleNamespace
    from maton.dreamer import _runtime
    from dreamerv3.agent import Agent
    _, _, EvaluationAgent = _runtime()
    carry = ({}, {"feature": 1}, {}, {"action": np.array([0.9])})
    monkeypatch.setattr(Agent, "policy", lambda self, c, o, m: (carry, carry[-1], {}))
    model = object.__new__(EvaluationAgent)
    model.feat2tensor = lambda feature: feature
    model.pol = lambda feature, bdims: {"action": SimpleNamespace(pred=lambda: np.array([0.2]))}
    updated, action, _ = model.policy(carry, {}, "eval")
    assert np.array_equal(action["action"], [0.2])
    assert updated[-1] is action
    _, sampled, _ = model.policy(carry, {}, "train")
    assert np.array_equal(sampled["action"], [0.9])


def test_pause_and_resume_keeps_budget_counters_and_curriculum(tmp_path, monkeypatch):
    Env = fake_runtime(monkeypatch)
    training = TrainingConfig(steps=8, checkpoint_every=3)
    paused = dreamer.train(Env(), DreamerConfig(**TINY, batch_length=2, train_every=2), training, tmp_path,
                           pause=lambda step: step >= 4)
    assert not paused["complete"] and paused["steps"] == 4 and not (tmp_path / "dreamer.pkl").exists()
    resumed = dreamer.train(Env(), DreamerConfig(**TINY, batch_length=2, train_every=2), training, tmp_path)
    assert resumed["complete"] and resumed["steps"] == 8
    assert resumed["episodes"] == 4 and resumed["curriculum"]["complete"]
    assert (tmp_path / "dreamer.pkl").exists()


def test_continuation_resets_optimizer_counters_and_curriculum(tmp_path, monkeypatch):
    import pickle
    Env = fake_runtime(monkeypatch)
    elements, embodied, Base = dreamer._runtime()
    loads = []

    class Agent(Base):
        def save(self):
            return {'params': {'weight': np.zeros(1), 'opt/momentum': np.zeros(1)},
                    'counters': {'updates': 0, 'batches': 0, 'actions': 0}}

        def load(self, state):
            loads.append(state)

    monkeypatch.setattr(dreamer, '_runtime', lambda: (elements, embodied, Agent))
    source = tmp_path / 'source'
    dreamer.train(Env(), DreamerConfig(**TINY, batch_length=2, train_every=2), TrainingConfig(steps=8), source)
    checkpoint = source / 'dreamer.pkl'
    with checkpoint.open('rb') as stream:
        payload = pickle.load(stream)
    payload['agent']['params']['weight'][:] = 5
    payload['agent']['params']['opt/momentum'][:] = 9
    payload['agent']['counters'] = dict(updates=99, batches=99, actions=99)
    with checkpoint.open('wb') as stream:
        pickle.dump(payload, stream)
    result = dreamer.train(Env(), DreamerConfig(**TINY, batch_length=2, train_every=2), TrainingConfig(steps=1),
                           tmp_path / 'child', checkpoint=checkpoint)
    assert result['steps'] == 1 and result['curriculum']['level'] == 0
    assert loads[0]['params']['weight'][0] == 5
    assert loads[0]['params']['opt/momentum'][0] == 0
    assert loads[0]['counters'] == dict(updates=0, batches=0, actions=0)


def test_checkpoints_without_layers_load_the_one_layer_architecture(tmp_path, monkeypatch):
    import pickle

    Env = fake_runtime(monkeypatch)
    dreamer.train(Env(), DreamerConfig(batch_length=2, train_every=2), TrainingConfig(steps=4), tmp_path)
    assert dreamer.load_agent(tmp_path / 'dreamer.pkl').agent.config.policy.layers == 3
    payload = pickle.loads((tmp_path / 'dreamer.pkl').read_bytes())
    for name in ('layers', 'blocks'):  # saved before these settings existed
        del payload['config'][name]
    (tmp_path / 'legacy.pkl').write_bytes(pickle.dumps(payload))
    config = dreamer.load_agent(tmp_path / 'legacy.pkl').agent.config
    assert config.policy.layers == config.enc.simple.layers == 1 and config.dyn.rssm.blocks == 4


def test_parallel_dreamer_workers_start_fresh_when_efficiency_changes(tmp_path, monkeypatch):
    Env = fake_runtime(monkeypatch)
    elements, embodied, Base = dreamer._runtime()

    class EfficientEnv(Env):
        curriculum = CurriculumConfig((Level('hard', 2, Env.flat),
                                       Level('efficient', 2, Env.flat, efficiency_penalty=2.0)))

        def step_with_efficiency(self, state, action, weight):
            return self.step(state, action)._replace(reward=1 - weight)

    buffers = []

    class Replay(embodied.Replay):
        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            self.rows = []
            buffers.append(self.rows)

        def add(self, step, worker=0):
            self.rows.append((worker, float(step['reward']), bool(step['is_first'])))
            super().add(step, worker)

    monkeypatch.setattr(embodied, 'Replay', Replay)
    monkeypatch.setattr(dreamer, '_runtime', lambda: (elements, embodied, Base))
    result = dreamer.train(EfficientEnv(), DreamerConfig(**TINY, num_envs=2, batch_length=2, train_every=2),
                           TrainingConfig(steps=8, checkpoint_every=4), tmp_path)
    assert result['steps'] == 8 and result['episodes'] == 4
    assert result['curriculum']['complete']
    assert buffers[0] == [(0, 0.0, True), (1, 0.0, True), (0, 1.0, False), (1, 1.0, False)]
    assert buffers[1][:4] == [(0, 0.0, True), (1, 0.0, True), (0, -1.0, False), (1, -1.0, False)]


def test_upstream_dreamer_trains_on_multiple_devices(tmp_path, monkeypatch):
    device_count = len(jax.local_devices(backend='cpu'))
    if device_count < 2:
        pytest.skip('requires multiple JAX CPU devices')
    runtime = dreamer._runtime
    Env = fake_runtime(monkeypatch)
    monkeypatch.setattr(dreamer, '_runtime', runtime)

    class EfficientEnv(Env):
        curriculum = CurriculumConfig((Level('hard', 4, Env.flat),
                                       Level('efficient', 2, Env.flat, efficiency_penalty=2.0)))

        def step_with_efficiency(self, state, action, weight):
            return self.step(state, action)._replace(reward=1 - weight)

    config = DreamerConfig(**TINY, num_envs=2, batch_size=device_count, batch_length=2, train_every=2, multi_device=True)
    training = TrainingConfig(steps=20, checkpoint_every=4)
    result = dreamer.train(EfficientEnv(), config, training, tmp_path)
    assert result['complete'] and result['curriculum']['complete']
    assert result['updates'] > 0
    assert (tmp_path / 'dreamer-00000012.pkl').is_file()
    agent = dreamer.load_agent(tmp_path / 'dreamer.pkl')
    assert agent.agent.train_mesh.size == 1
    assert agent.curriculum_level == 1


def test_dreamer_symmetry_augmentation(tmp_path, monkeypatch):
    elements, embodied, _ = dreamer._runtime()
    BaseEnv = fake_runtime(monkeypatch)
    seen = []

    class SymmetricAgent:
        def __init__(self, obs_space, act_space, config):
            self.config = config
            self.n_actions = types.SimpleNamespace(value=0)

        def init_train(self, size):
            return None

        def init_policy(self, size):
            return None

        def stream(self, stream):
            return stream

        def policy(self, carry, obs, mode):
            action = np.tile(np.array([0.25, -0.75], np.float32), (len(obs['vector']), 1))
            return carry, {'action': action}, {}

        def train(self, carry, batch):
            seen.append((batch['vector'].copy(), batch['action'].copy()))
            return carry, {}, {'loss': np.array(1.)}

        def save(self):
            return {'params': {'weight': np.zeros(1)}}

        def load(self, state):
            pass

    class SymmetricEnv(BaseEnv):
        def observation(self, state):
            return jnp.array([state.steps + 1.0, -(state.steps + 1.0)], dtype=jnp.float32)

        def symmetry(self):
            return np.array([1, 0], np.int32), np.array([1, 0], np.int32)

    monkeypatch.setattr(dreamer, '_runtime', lambda: (elements, embodied, SymmetricAgent))
    config = DreamerConfig(**TINY, batch_size=4, batch_length=2, train_every=2)
    with pytest.raises(ValueError, match='mirror-symmetric'):
        dreamer.train(BaseEnv(), config, TrainingConfig(steps=8, symmetry=True), tmp_path / 'bad')

    result = dreamer.train(SymmetricEnv(), config, TrainingConfig(steps=16, symmetry=True), tmp_path / 'sym', seed=0)
    assert result['complete'] and result['updates'] > 0
    assert seen
    vectors = np.concatenate([v for v, _ in seen], axis=0)
    actions = np.concatenate([a for _, a in seen], axis=0)
    # Unflipped samples have vector[..., 0] > 0 and action[..., 0] > 0; flipped have both < 0.
    assert np.any(vectors[:, 0, 0] > 0) and np.any(vectors[:, 0, 0] < 0)
    assert np.any(actions[:, 0, 0] > 0) and np.any(actions[:, 0, 0] < 0)


def test_replay_samples_endless_streams_across_chunks_and_eviction():
    """Continual workers never send is_last: upstream replay must still sample and evict."""
    _, embodied, _ = dreamer._runtime()
    replay = embodied.Replay(length=4, capacity=16, chunksize=8, seed=0)
    for step in range(200):
        for worker in range(2):
            replay.add(dict(vector=np.float32([step]), is_first=np.bool_(step == 0), is_last=np.bool_(False)),
                       worker=worker)
    assert len(replay) == 16 and len(replay.chunks) < 8  # old chunks are freed
    batch = replay.sample(8)
    np.testing.assert_array_equal(np.diff(batch['vector'][..., 0], axis=1), 1)
    assert not batch['is_last'].any()


def test_continual_training_keeps_one_replay_across_regimes(tmp_path, monkeypatch):
    import json
    from maton.env import EnvConfig, WalkerEnv
    from maton.plots import plot_training
    from maton.walker import WalkerConfig

    elements, embodied, _ = dreamer._runtime()
    observed, batches, buffers, resets = [], [], [], []

    class Agent:
        def __init__(self, obs_space, act_space, config):
            pass

        def init_train(self, size):
            return None

        def init_policy(self, size):
            return None

        def stream(self, stream):
            return stream

        def policy(self, carry, obs, mode):
            observed.append((obs['is_first'].copy(), obs['is_last'].copy()))
            return carry, {'action': np.zeros((len(obs['vector']), 4), np.float32)}, {}

        def train(self, carry, batch):
            batches.append(batch['is_last'].any())
            return carry, {}, {'loss': np.array(1.)}

        def save(self):
            return {'params': {'weight': np.zeros(1)}}

        def load(self, state):
            pass

    class Replay(embodied.Replay):
        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            buffers.append(self)

    monkeypatch.setattr(embodied, 'Replay', Replay)
    monkeypatch.setattr(dreamer, '_runtime', lambda: (elements, embodied, Agent))
    monkeypatch.setattr(dreamer, 'WINDOW', 8)
    flat = TerrainConfig(slots=6, spacing=1.0, block_frequency=0, gap_frequency=0)
    curriculum = CurriculumConfig((Level('calm', 1, flat), Level('slippery', 1, flat, friction_scale=0.5,
                                                                 efficiency_penalty=0.5)), regime_steps=6)
    env = WalkerEnv(EnvConfig(continual=True, frame_skip=1, linear_velocities=True, world_frame_lidar=True),
                    curriculum=curriculum, walker=WalkerConfig.load('configs/walkers/biped-continual.toml'))
    reset = env.reset
    monkeypatch.setattr(env, 'reset', lambda *args: resets.append(args) or reset(*args))
    config = DreamerConfig(**TINY, num_envs=2, batch_size=2, batch_length=4, train_every=4)
    training = TrainingConfig(steps=32, checkpoint_every=16, symmetry=True)

    result = dreamer.train(env, config, training, tmp_path)
    assert result['complete'] and result['updates'] > 0 and result['episodes'] == 0
    assert len(buffers) == 1 and len(buffers[0]) == 32 - 2 * 3  # nothing was cleared
    assert not any(last.any() for _, last in observed) and not any(batches)
    assert [bool(first.any()) for first, _ in observed] == [True] + [False] * 15  # no worker ever reset
    rows = [row for line in (tmp_path / 'metrics.jsonl').read_text().splitlines()
            if 'window_return' in (row := json.loads(line))]
    # Regimes switch at 6 and 12 actions per worker: 12 and 24 transitions.
    assert [(row['step'], row['regime_name']) for row in rows] == [
        (8, 'calm'), (12, 'calm'), (16, 'slippery'), (24, 'slippery'), (32, 'calm')]
    assert result['last'] == rows[-1]
    assert result['curriculum']['name'] == 'calm'
    assert {'window_return', 'mean_speed', 'fallen_fraction'} <= rows[0].keys()
    assert plot_training(tmp_path, tmp_path / 'training.png').read_bytes().startswith(b'\x89PNG')


def test_continual_resume_continues_the_regime_schedule(tmp_path, monkeypatch):
    from maton.env import EnvConfig, WalkerEnv

    fake_runtime(monkeypatch)
    elements, embodied, Base = dreamer._runtime()

    class Agent(Base):
        def __init__(self, obs_space, act_space, config):
            pass

        def policy(self, carry, obs, mode):
            return carry, {'action': np.zeros((len(obs['vector']), 4), np.float32)}, {}

    monkeypatch.setattr(dreamer, '_runtime', lambda: (elements, embodied, Agent))
    flat = TerrainConfig(slots=6, spacing=1.0, block_frequency=0, gap_frequency=0)
    curriculum = CurriculumConfig(tuple(Level(name, 1, flat) for name in ('a', 'b', 'c')), regime_steps=4)
    env = WalkerEnv(EnvConfig(continual=True, frame_skip=1), curriculum=curriculum)
    config = DreamerConfig(**TINY, batch_length=2, train_every=2)
    training = TrainingConfig(steps=12, checkpoint_every=4)
    paused = dreamer.train(env, config, training, tmp_path, pause=lambda step: step >= 6)
    assert paused['curriculum']['name'] == 'b'
    resumed = dreamer.train(env, config, training, tmp_path)
    # Twelve actions in total reach the fourth period, which wraps to the first regime;
    # restarting the schedule on resume would have ended in 'b'.
    assert resumed['complete'] and resumed['curriculum']['name'] == 'a'
    assert resumed['last']['regime_name'] == 'c'  # the regime the final window's actions ran in
