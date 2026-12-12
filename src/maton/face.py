"""Convert replay diagnostics to profile strokes shared by video and canvas."""

from typing import Any, NamedTuple

import numpy as np

from maton.walker import Face


SURPRISE_ONSET = 0.70  # standard deviations above the rollout mean
SURPRISE_PEAK = 2.8


class Expression(NamedTuple):
    smile: float = 0.0
    surprise: float = 0.0  # episode z-score of smoothed surprise


def _follow(current: float, target: float, dt: float, seconds: float) -> float:
    return current + (target - current) * -np.expm1(-dt / seconds)


def _z_score(values: np.ndarray) -> np.ndarray:
    spread = values.std()
    return (values - values.mean()) / spread if spread > 1e-8 else np.zeros_like(values)


def expressions(dt: float, rewards: np.ndarray, td_error: np.ndarray | None = None) -> list[Expression]:
    """One expression per pose, including the initial and final pose."""
    if not rewards.size:
        return [Expression()]
    rate = rewards / dt
    surprise = None if td_error is None else np.abs(td_error)
    reward_baseline = 0.0
    mouth_average = float(rate[0])
    smoothed = float(abs(rate[0]) if surprise is None else surprise[0])
    smoothed_reward = np.empty(len(rate))
    smoothed_surprise = np.empty(len(rate))
    for index, reward in enumerate(rate):
        # Reward-only episodes react to deviations from their recent reward rate.
        if surprise is None:
            target = abs(reward - reward_baseline)
            reward_baseline = _follow(reward_baseline, float(np.clip(reward, -60, 60)), dt, 0.3)
        else:
            target = surprise[index]
        mouth_average = _follow(mouth_average, reward, dt, 0.4)
        smoothed = _follow(smoothed, target, dt, 0.035 if target > smoothed else 0.64)
        smoothed_reward[index] = mouth_average
        smoothed_surprise[index] = smoothed
    reward_z = _z_score(smoothed_reward)
    neutral_reward = min(0.0, float(np.quantile(reward_z, 0.4)))
    smiles = np.tanh((reward_z - neutral_reward) / 2)
    relative = _z_score(smoothed_surprise)
    result = [Expression()]
    result.extend(Expression(smile, score) for smile, score in zip(smiles, relative, strict=True))
    return result


def _curve(start: tuple[float, float], control: tuple[float, float],
           end: tuple[float, float]) -> np.ndarray:
    t = np.linspace(0, 1, 7)[:, None]
    return (1 - t) ** 2 * np.asarray(start) + 2 * t * (1 - t) * np.asarray(control) + t ** 2 * np.asarray(end)


def strokes(data: Any, body: int, face: Face, expression: Expression) -> tuple[np.ndarray, ...]:
    """Profile polylines in world (x, z), transformed with the anchored body."""
    smile, surprise = expression
    reaction = float(np.clip((surprise - SURPRISE_ONSET) / (SURPRISE_PEAK - SURPRISE_ONSET), 0, 1)) ** 2
    arc = np.linspace(0, 2 * np.pi, 17)
    eye_half_height = 0.095 + 0.115 * reaction
    eye = np.column_stack((0.27 + 0.22 * np.cos(arc), 0.16 + eye_half_height * np.sin(arc)))
    pupil_half_height = 0.20 * eye_half_height
    pupil = np.array([[0.32, 0.16 - pupil_half_height], [0.32, 0.16 + pupil_half_height]])
    brow_z = 0.46 + 0.37 * reaction
    brow_arch = 0.025 + 0.105 * reaction
    eyebrow = _curve((0.04, brow_z - 0.03), (0.24, brow_z + brow_arch), (0.45, brow_z - 0.04))
    mouth = _curve((-0.10, -0.37), (0.26, -0.37 - 0.40 * smile), (0.61, -0.37))
    rotation = np.asarray(data.xmat[body]).reshape(3, 3)
    origin = data.xpos[body] + rotation @ np.asarray(face.pos)
    transform = rotation[np.ix_([0, 2], [0, 2])] * face.size
    return tuple(path @ transform.T + origin[[0, 2]] for path in (eye, pupil, eyebrow, mouth))
