"""Trainer registry: names, modules, and checkpoints, without importing JAX.

Each trainer module `maton.<name>` exposes:

- `Config`: frozen dataclass of the job's `[<name>]` table.
- `train(env, config, training, output, seed, pause=..., checkpoint=None) -> dict`:
  writes checkpoints under `output`; initializes model weights from `checkpoint` only
  when no exact resume state exists.
- `load_agent(checkpoint, **options) -> Agent`: a seeded evaluation controller; options are
  evaluation overrides the trainer supports (TD-MPC2: `mpc`).
"""

from dataclasses import dataclass
import importlib
from pathlib import Path
from types import ModuleType
from typing import NamedTuple, Protocol

import numpy as np


class Decision(NamedTuple):
    action: np.ndarray
    value: float
    entropy: float  # nats per motor


class Agent(Protocol):
    """Evaluation controller: deterministic for a fixed checkpoint and reset."""
    curriculum_level: int
    discount: float

    def reset(self) -> None: ...

    def __call__(self, observation: np.ndarray) -> np.ndarray: ...

    def decision(self, observation: np.ndarray) -> Decision: ...


@dataclass(frozen=True)
class Algorithm:
    name: str
    final: str  # final checkpoint, relative to the training directory
    snapshot: str  # periodic checkpoint; `{step}` is the zero-padded transition count
    # Evaluation steps one walker at a time: per-step GPU launches dominate small policies,
    # so they evaluate on the CPU. None keeps JAX's default (e.g. TD-MPC2's planner on GPU).
    evaluation_platform: str | None = 'cpu'

    def load(self) -> ModuleType:
        return importlib.import_module(f'maton.{self.name}')

    def checkpoint(self, train: Path, step: str | None = None) -> Path:
        return train / (self.final if step is None else self.snapshot.format(step=step))


ALGORITHMS = {algorithm.name: algorithm for algorithm in (
    Algorithm('ppo', 'policy.eqx', 'checkpoints/step-{step}.eqx'),
    Algorithm('dreamer', 'dreamer.pkl', 'dreamer-{step}.pkl'),
    Algorithm('tdmpc2', 'tdmpc2.eqx', 'checkpoints/step-{step}.eqx', evaluation_platform=None),
    Algorithm('sac', 'sac.eqx', 'checkpoints/step-{step}.eqx'),
)}


def use_evaluation_platform(name: str) -> None:
    """Evaluate `name`'s agents on its evaluation platform; call before any JAX backend starts."""
    if (platform := algorithm(name).evaluation_platform) is not None:
        import jax
        jax.config.update('jax_platforms', platform)


def algorithm(name: str) -> Algorithm:
    if name not in ALGORITHMS:
        raise ValueError(f'Job algorithm must be one of {sorted(ALGORITHMS)}')
    return ALGORITHMS[name]
