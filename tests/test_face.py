from dataclasses import replace
import json
from types import SimpleNamespace

import jax.numpy as jnp
import numpy as np
import pytest

from maton.algorithms import Decision
from maton.diagnostics import squashed_entropy
from maton.env import EnvConfig, WalkerEnv
from maton.face import Expression, expressions, strokes
from maton import replay
from maton.rendering import trace_episode
from maton.terrain import TerrainConfig
from maton.walker import Face, WalkerConfig


def test_squashed_entropy_detects_saturation_at_fixed_std():
    mean = jnp.array([[0.0, 0.0], [3.0, -3.0]])
    entropy = squashed_entropy(mean, jnp.full(mean.shape, -1.6))
    assert entropy.shape == (2,)
    assert entropy[1] < entropy[0] - 3


def test_expression_channels_and_body_transform():
    rewards = np.full(12, 0.5)
    residual = np.zeros(12)
    residual[1] = 2
    sequence = expressions(0.04, rewards, residual)
    assert sequence[0].smile == sequence[0].surprise == 0
    assert sequence[2].surprise > sequence[3].surprise > 0
    assert all(frame.smile == 0 for frame in sequence)

    face = Face("head", (0.04, 0.0, 0.08))
    data = SimpleNamespace(xmat=np.eye(3)[None], xpos=np.zeros((1, 3)))
    frontal = strokes(data, 0, face, Expression())
    data.xmat[0] = [[0, 0, 1], [0, 1, 0], [-1, 0, 0]]
    data.xpos[0] = [2, 0, 3]
    turned = strokes(data, 0, face, Expression())
    for before, after in zip(frontal, turned, strict=True):
        np.testing.assert_allclose(after, np.column_stack((2 + before[:, 1], 3 - before[:, 0])))


def test_surprise_is_z_scored_after_smoothing_without_early_clipping():
    dt = 0.04
    residual = np.array([0, 2, -2, 0])
    rise, fall = np.exp(-dt / 0.035), np.exp(-dt / 0.64)
    smoothed = np.array([0, 2 * (1 - rise), 2 * (1 - rise**2), 2 * (1 - rise**2) * fall])
    expected = (smoothed - smoothed.mean()) / smoothed.std()
    for amplitude in (1, 100):
        sequence = expressions(dt, np.zeros(4), amplitude * residual)
        np.testing.assert_allclose([frame.surprise for frame in sequence[1:]], expected)


def test_mouth_z_scores_reward_after_slow_smoothing():
    dt = 0.04
    reward_rate = np.array([0., 1., 1., 1.])
    smoothed = 1 - np.exp(-np.arange(4) * dt / 0.4)
    expected = np.tanh((smoothed - np.quantile(smoothed, 0.4)) / (2 * smoothed.std()))
    for rate in (reward_rate, 100 * reward_rate + 25):
        poses = expressions(dt, rate * dt)
        assert poses[0].smile == 0
        np.testing.assert_allclose([pose.smile for pose in poses[1:]], expected)


@pytest.mark.parametrize("residual", [None, np.full(4, -2)])
def test_constant_surprise_keeps_a_resting_expression(residual):
    sequence = expressions(0.04, np.zeros(4), residual)
    assert all(frame.surprise == 0 for frame in sequence)


def test_eye_stays_open_at_rest_and_brow_moves_farther_on_surprise():
    face = Face("head", (0.0, 0.0, 0.0))
    data = SimpleNamespace(xmat=np.eye(3)[None], xpos=np.zeros((1, 3)))
    resting, pupil, low_brow, _ = strokes(data, 0, face, Expression())
    quiet, _, quiet_brow, _ = strokes(data, 0, face, Expression(surprise=0.70))
    started, _, started_brow, _ = strokes(data, 0, face, Expression(surprise=0.85))
    middle, _, middle_brow, _ = strokes(data, 0, face, Expression(surprise=(0.70 + 2.8) / 2))
    wide, _, high_brow, _ = strokes(data, 0, face, Expression(surprise=2.8))
    np.testing.assert_array_equal(quiet, resting)
    np.testing.assert_array_equal(quiet_brow, low_brow)
    assert np.ptp(started[:, 1]) > np.ptp(resting[:, 1])
    assert started_brow[:, 1].mean() > low_brow[:, 1].mean()
    resting_height, middle_height, wide_height = (np.ptp(eye[:, 1]) for eye in (resting, middle, wide))
    assert 0 < np.ptp(pupil[:, 1]) < resting_height < middle_height < wide_height
    brow_travel = (high_brow[:, 1] - low_brow[:, 1]).mean()
    assert brow_travel > wide_height - resting_height
    np.testing.assert_allclose(middle_brow, low_brow + 0.25 * (high_brow - low_brow))


def test_primary_biped_face_renders_with_or_without_recorded_anchor(tmp_path):
    walker = WalkerConfig.load("configs/walkers/biped.toml")
    assert walker.face is not None and walker.face.body == "torso"
    env = WalkerEnv(EnvConfig(episode_length=1, frame_skip=1),
                    TerrainConfig(slots=1, block_frequency=0, gap_frequency=0), walker=walker)
    episode = replay.record(env, lambda _: np.zeros(env.action_size), tmp_path / "episode", seed=1)
    metadata_path = episode / "episode.json"
    metadata = json.loads(metadata_path.read_text())
    assert metadata.pop("face")["body"] == "torso"
    face = trace_episode(episode)["face"]
    metadata_path.write_text(json.dumps(metadata))
    assert trace_episode(episode)["face"] == face


@pytest.mark.parametrize("terminated", [True, False])
def test_human_replay_aligns_diagnostics_and_face_frames(tmp_path, monkeypatch, terminated):
    walker = WalkerConfig.load("configs/walkers/human.toml")
    env = WalkerEnv(EnvConfig(episode_length=2, frame_skip=1),
                    TerrainConfig(slots=1, block_frequency=0, gap_frequency=0), walker=walker)
    transition = replay._transition

    def step(environment, state, action, weight):
        following, work = transition(environment, state, action, weight)
        if terminated and bool(following.truncated):
            return replace(following, terminated=jnp.array(True), truncated=jnp.array(False)), work
        return following, work

    class Policy:
        discount = 0.5
        count = 0

        def __call__(self, observation):
            raise AssertionError("Face recording should use policy diagnostics")

        def decision(self, observation):
            self.count += 1
            return Decision(np.zeros(env.action_size), float(self.count), float(self.count - 3))

    monkeypatch.setattr(replay, "_transition", step)
    episode = replay.record(env, Policy(), tmp_path / "episode", seed=1)
    with np.load(episode / "trajectory.npz") as saved:
        np.testing.assert_allclose(saved["critic_td_error"] - saved["rewards"],
                                   [0, -2 if terminated else -0.5])
        np.testing.assert_allclose(saved["policy_entropy"], [-2, -1, -1 if terminated else 0])
    trace = trace_episode(episode)
    assert len(trace["face"]["frames"]) == len(trace["frames"]) == 3
    assert all(len(frame) == 2 * sum(trace["face"]["paths"]) for frame in trace["face"]["frames"])
