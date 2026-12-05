"""Shared training settings, measured in environment transitions."""

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class TrainingConfig:
    steps: int = 256
    learning_rate: float = 1e-4
    checkpoint_every: int = 64
    start_level: int = 1  # curriculum level (1-based) for fresh training, e.g. where a continued source left off

    def __post_init__(self):
        for name in ("steps", "checkpoint_every", "start_level"):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"training.{name} must be a positive integer")
        if not math.isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise ValueError("training.learning_rate must be finite and positive")

    def checkpoint_due(self, previous: int, current: int) -> bool:
        """Save once when a collection batch crosses one or more thresholds."""
        return current // self.checkpoint_every > previous // self.checkpoint_every


def environment_step(env, state, action):
    """Apply the episode's level reward, including during parallel level transitions."""
    import jax.numpy as jnp
    shaped = getattr(env, "step_with_efficiency", None)
    if shaped is None:
        return env.step(state, action)
    weights = jnp.asarray([level.efficiency_penalty for level in env.curriculum.levels], dtype=jnp.float32)
    return shaped(state, action, weights[state.level])


def select_environments(mask, fresh, old):
    """Replace the state of selected lanes in a batched environment pytree."""
    import jax
    import jax.numpy as jnp

    return jax.tree.map(lambda new, previous: jnp.where(
        mask.reshape(mask.shape + (1,) * (new.ndim - 1)), new, previous), fresh, old)
