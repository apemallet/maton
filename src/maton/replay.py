"""Record physics trajectories and summarize saved evaluations."""

from collections.abc import Callable
from dataclasses import asdict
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
    face = env.walker.face
    decision = getattr(policy, "decision", None) if face is not None else None
    values, entropies = [], []
    for _ in range(env.config.episode_length):
        obs = np.asarray(observe(state))
        if decision is not None:
            step = decision(obs)
            values.append(step.value)
            entropies.append(step.entropy)
            control = np.asarray(step.action, dtype=np.float32)
        else:
            control = np.asarray(policy(obs), dtype=np.float32)
        if control.shape != (env.action_size,) or not np.isfinite(control).all():
            raise ValueError(f"Policy must return {env.action_size} finite motor actions")
        state, energy = transition(state, control)
        work.append(float(energy))
        observations.append(obs)
        actions.append(control)
        rewards.append(float(state.reward))
        positions.append(np.asarray(state.data.qpos))
        velocities.append(np.asarray(state.data.qvel))
        if bool(state.terminated) or bool(state.truncated):
            break
    if not np.isfinite(positions).all():
        raise FloatingPointError("Non-finite simulation state during evaluation")
    diagnostics = {}
    if decision is not None:
        if bool(state.terminated):
            values.append(0.0)
            entropies.append(entropies[-1])
        else:  # Time limits still bootstrap using the final observation.
            final = decision(np.asarray(observe(state)))
            values.append(final.value)
            entropies.append(final.entropy)
        td_error = np.asarray(rewards) + getattr(policy, "discount") * np.asarray(values[1:]) - values[:-1]
        if not np.isfinite(td_error).all() or not np.isfinite(entropies).all():
            raise FloatingPointError("Non-finite policy diagnostics during evaluation")
        diagnostics = dict(critic_td_error=td_error, policy_entropy=np.asarray(entropies))
    physics = np.asarray(state.physics, float)  # friction, mass, strength, gravity scales
    model = env.cpu_model(state)
    mujoco.mj_saveLastXML(str(output / "model.xml"), model)  # pyright: ignore[reportAttributeAccessIssue]
    np.savez_compressed(output / "trajectory.npz", qpos=np.asarray(positions),
                        qvel=np.asarray(velocities), actions=np.asarray(actions),
                        rewards=np.asarray(rewards), observations=np.asarray(observations),
                        terrain=np.asarray(state.terrain), work_joules=np.asarray(work),
                        physics=physics, **diagnostics)
    summary: dict[str, Any] = dict(seed=seed, steps=len(rewards), reward=sum(rewards),
                   level=level, level_name=env.curriculum.levels[level].name,
                   success=bool(state.success),
                   distance=float(positions[-1][0] - positions[0][0]),
                   terminated=bool(state.terminated), truncated=bool(state.truncated),
                   dt=env.config.timestep * env.config.frame_skip,
                   lidar_count=env.config.lidar_count, lidar_range=env.config.lidar_range,
                   physics=dict(zip(("friction", "mass", "strength", "gravity"), physics.tolist())))
    if face is not None:
        summary["face"] = asdict(face)
    summary['work_joules'] = sum(work)
    summary['seconds'] = len(rewards) * summary['dt']
    # Report efficiency only for completed crossings; failure cannot look efficient by stopping.
    weight = float(env.episode_weight(physics))  # this episode's mass and gravity
    summary['cost_of_transport'] = (sum(work) / (weight * summary['distance'])
                                    if summary['success'] and summary['distance'] > 0 else None)
    poses = np.asarray(positions)
    heights = poses[:, 1] + env.walker.spawn_height
    from maton.terrain import floor_elevation, rectangles
    if not env.config.terrain_relative_height:  # base floor, matching WalkerEnv.height
        heights -= np.asarray(floor_elevation(jnp.asarray(poses[:, 0]), state.terrain, env.terrain_config))
    else:
        rect = np.asarray(rectangles(state.terrain, env.terrain_config))
        inside = (poses[:, 0, None] >= rect[:, 0]) & (poses[:, 0, None] <= rect[:, 1])
        floor = np.max(np.where(inside, rect[:, 2], -np.inf), axis=1)
        heights -= np.where(np.isfinite(floor), floor, 0.0)
    summary["upright_fraction"] = float(np.mean((heights >= 0.5 * env.walker.spawn_height) &
                                                (np.cos(poses[:, 2]) >= np.cos(1.4))))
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
