"""Deterministic policy diagnostics for evaluation replays."""

import jax
import jax.numpy as jnp
from jaxtyping import Array
import numpy as np


def squashed_entropy(mean: Array, log_std: Array) -> Array:
    """Entropy per motor after tanh, using Gauss–Hermite quadrature."""
    nodes, weights = np.polynomial.hermite.hermgauss(32)
    samples = mean[..., None] + jnp.exp(log_std[..., None]) * jnp.asarray(np.sqrt(2) * nodes, mean.dtype)
    log_jacobian = 2 * (jnp.log(2.0) - samples - jax.nn.softplus(-2 * samples))
    correction = log_jacobian @ jnp.asarray(weights / np.sqrt(np.pi), mean.dtype)
    return (log_std + 0.5 * jnp.log(2 * jnp.pi * jnp.e) + correction).mean(axis=-1)
