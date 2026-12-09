"""Record physics trajectories and summarize saved evaluations."""

from collections.abc import Callable
from functools import partial
import json
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import mujoco


# Compiled once per environment and reused across episodes; level and weight are traced.
@partial(jax.jit, static_argnums=0)
def _reset(env: Any, key: jax.Array, level: jax.Array) -> Any:
    return env.reset(key, level, replay=False)


@partial(jax.jit, static_argnums=0)
def _transition(env: Any, state: Any, action: jax.Array, weight: jax.Array) -> Any:
    return env.transition(state, action, weight)


@partial(jax.jit, static_argnums=0)
def _observe(env: Any, state: Any) -> jax.Array:
    return env.observation(state)


def record(env: Any, policy: Callable, output: Path, seed: int, level: int = 0) -> Path:
    if not 0 <= level < len(env.curriculum.levels):
        raise ValueError("Invalid curriculum level")
    output.mkdir(parents=True, exist_ok=False)
    state = _reset(env, jax.random.key(seed), jnp.asarray(level))
    weight = jnp.float32(env.curriculum.levels[level].efficiency_penalty)
    transition = lambda state, action: _transition(env, state, action, weight)
    observe = lambda state: _observe(env, state)
    positions = [np.asarray(state.data.qpos)]
    velocities = [np.asarray(state.data.qvel)]
    actions, rewards, observations, work = [], [], [], []
    moved, fallen = [], [bool(state.fallen)]
    for _ in range(env.config.episode_length):
        obs = np.asarray(observe(state))
        control = np.asarray(policy(obs), dtype=np.float32)
        if control.shape != (env.action_size,) or not np.isfinite(control).all():
            raise ValueError(f"Policy must return {env.action_size} finite motor actions")
        state, energy = transition(state, control)
        work.append(float(energy))
        observations.append(obs)
        actions.append(control)
        rewards.append(float(state.reward))
        moved.append(float(state.dx))
        fallen.append(bool(state.fallen))
        positions.append(np.asarray(state.data.qpos))
        velocities.append(np.asarray(state.data.qvel))
        if bool(state.terminated) or bool(state.truncated):
            break
    if not np.isfinite(positions).all():
        raise FloatingPointError("Non-finite simulation state during evaluation")
    physics = np.asarray(state.physics, float)  # friction, mass, strength, gravity scales
    model = env.cpu_model(state)
    mujoco.mj_saveLastXML(str(output / "model.xml"), model)  # pyright: ignore[reportAttributeAccessIssue]
    np.savez_compressed(output / "trajectory.npz", qpos=np.asarray(positions),
                        qvel=np.asarray(velocities), actions=np.asarray(actions),
                        rewards=np.asarray(rewards), observations=np.asarray(observations),
                        terrain=np.asarray(state.terrain), work_joules=np.asarray(work),
                        physics=physics)
    # Continual coordinates shift back as the terrain scrolls, so only per-action distances add up.
    distance = sum(moved) if env.config.continual else float(positions[-1][0] - positions[0][0])
    summary: dict[str, Any] = dict(seed=seed, steps=len(rewards), reward=sum(rewards),
                   level=level, level_name=env.curriculum.levels[level].name,
                   success=bool(state.success),
                   distance=distance,
                   terminated=bool(state.terminated), truncated=bool(state.truncated),
                   dt=env.config.timestep * env.config.frame_skip,
                   lidar_count=env.config.lidar_count, lidar_range=env.config.lidar_range,
                   world_frame_lidar=env.config.world_frame_lidar,
                   physics=dict(zip(("friction", "mass", "strength", "gravity"), physics.tolist())))
    summary['work_joules'] = sum(work)
    summary['seconds'] = len(rewards) * summary['dt']
    # Report efficiency only for completed crossings; failure cannot look efficient by stopping.
    weight = float(env.episode_weight(physics))  # this episode's mass and gravity
    summary['cost_of_transport'] = (sum(work) / (weight * summary['distance'])
                                    if summary['success'] and summary['distance'] > 0 else None)
    summary["upright_fraction"] = float(1.0 - np.mean(fallen))
    (output / "episode.json").write_text(json.dumps(summary, indent=2) + "\n")
    return output


def evaluate(env: Any, agent: Any, output: Path, seed: int, episodes: int, level: int) -> dict:
    """Record `episodes` consecutive seeds into output/episode-XXXX and summarize them."""
    paths = []
    for index in range(episodes):
        agent.reset()
        paths.append(record(env, agent, output / f"episode-{index:04d}", seed + index, level))
    return summarize_episodes(paths, output / "summary.json")


def summarize_episodes(episodes: list[Path], output: Path) -> dict:
    """Summarize held-out checkpoint rollouts, keeping per-seed evidence."""
    if not episodes:
        raise ValueError("At least one episode is required")
    records = [json.loads((episode / "episode.json").read_text()) for episode in episodes]
    summary: dict[str, Any] = dict(episodes=len(records), successes=sum(row["success"] for row in records),
                   success_rate=float(np.mean([row["success"] for row in records])),
                   mean_distance=float(np.mean([row["distance"] for row in records])),
                   mean_return=float(np.mean([row["reward"] for row in records])),
                   mean_upright_fraction=float(np.mean([row["upright_fraction"] for row in records])),
                   results=records)
    successful_costs = [row['cost_of_transport'] for row in records if row.get('cost_of_transport') is not None]
    summary['mean_work_joules'] = float(np.mean([row['work_joules'] for row in records]))
    summary['mean_successful_cost_of_transport'] = float(np.mean(successful_costs)) if successful_costs else None
    summary['mean_successful_seconds'] = (float(np.mean([row['seconds'] for row in records if row['success']]))
                                           if summary['successes'] else None)
    output.write_text(json.dumps(summary, indent=2) + "\n")
    return summary
