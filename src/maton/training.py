"""Shared training settings, measured in environment transitions."""

from dataclasses import dataclass
import math


def training_devices(multi_device: bool | None, *batch_sizes: int, backend: str | None = None):
    """Auto-select the largest compatible local GPU group; explicit opt-in requires all devices."""
    import jax

    if multi_device is False:
        return []
    devices = jax.local_devices(backend=backend)

    def compatible(count: int) -> bool:
        return all(size % count == 0 for size in batch_sizes)

    if multi_device is True:
        if not compatible(len(devices)):
            raise ValueError(f"Training batch dimensions {batch_sizes} must be divisible by the "
                             f"visible device count ({len(devices)})")
        return devices
    if devices[0].platform not in ("gpu", "cuda", "rocm"):
        return devices[:1]
    count = next(count for count in range(len(devices), 0, -1) if compatible(count))
    return devices[:count]


@dataclass(frozen=True)
class TrainingConfig:
    steps: int = 256
    learning_rate: float = 1e-4
    checkpoint_every: int = 64
    start_level: int = 1  # curriculum level (1-based) for fresh training, e.g. where a continued source left off
    symmetry: bool = False

    def __post_init__(self):
        for name in ("steps", "checkpoint_every", "start_level"):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"training.{name} must be a positive integer")
        if not math.isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise ValueError("training.learning_rate must be finite and positive")
        if type(self.symmetry) is not bool:
            raise ValueError("training.symmetry must be a boolean")

    def checkpoint_due(self, previous: int, current: int) -> bool:
        """Save once when a collection batch crosses one or more thresholds."""
        return current // self.checkpoint_every > previous // self.checkpoint_every


def resolve_symmetry(env, training: TrainingConfig):
    """Return `(obs_perm, act_perm)` when `training.symmetry` is enabled, or `None`."""
    if not training.symmetry:
        return None
    getter = getattr(env, "symmetry", None)
    symmetry = None if getter is None else getter()
    if symmetry is None:
        raise ValueError("training.symmetry requires a mirror-symmetric environment")
    return symmetry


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
