"""Configurable planar walkers with MJX dynamics and geometric range sensing."""
from copy import copy
from dataclasses import dataclass
import math
from typing import cast
from xml.etree import ElementTree as ET

import einx
import equinox as eqx
import jax
import jax.numpy as jnp
import mujoco
from mujoco import mjx
import numpy as np
from jaxtyping import Array

from maton.walker import WalkerConfig, default_walker
from maton.terrain import (FixedTerrain, TerrainConfig, course_boxes, floor_elevation, rectangle_count, rectangles,
                           sample_sliding_terrain, sample_slot, sample_terrain, sliding_floor_elevation,
                           sliding_rectangles)
from maton.curriculum import CurriculumConfig, Level


@dataclass(frozen=True)
class EnvConfig:
    timestep: float = 0.01
    frame_skip: int = 2
    episode_length: int = 500
    lidar_count: int = 9
    lidar_range: float = 3.0
    reset_noise: float = 0.01
    progress_scale: float = 1.0
    progress_mode: str = "distance"
    control_cost: float = 0.001
    control_mode: str = "torque"
    upright_reward: float = 0.0
    finish_reward: float = 0.0
    friction: float = 0.9
    angle_harmonics: int = 2
    fall_timeout: float = 1.0  # seconds continuously fallen before the episode fails
    terrain_relative_height: bool = False  # allow recovery while standing inside shallow pits
    sink_depth: float = 0.5  # torso this far below the original floor: trapped, episode fails
    # Per-episode physics randomization: each scale is drawn uniformly from 1 +/- this fraction.
    randomize_friction: float = 0.0
    randomize_mass: float = 0.0
    randomize_strength: float = 0.0  # motor torque
    randomize_gravity: float = 0.0
    # Fixed physics multipliers, applied with the randomized scales (e.g. held-out evaluations).
    mass_scale: float = 1.0
    strength_scale: float = 1.0
    gravity_scale: float = 1.0
    fall_penalty: float = 0.0  # reward deducted per simulated second spent fallen
    world_frame_lidar: bool = False  # rays keep world angles instead of tilting with the torso
    linear_velocities: bool = False  # angular rates as clipped scalars instead of Fourier features
    continual: bool = False  # one endless, reset-free lifetime on a sliding terrain window
    physics_ramp_steps: int = 50  # actions to blend into a new regime's physics
    spawn_pitch: float = 0.0  # initial torso pitch offset in radians, e.g. prone stand-up tests

    @property
    def randomization(self) -> tuple[float, float, float, float]:
        """Fractions in PHYSICS order: friction, mass, strength, gravity."""
        return (self.randomize_friction, self.randomize_mass, self.randomize_strength, self.randomize_gravity)

    @property
    def scales(self) -> tuple[float, float, float, float]:
        """Fixed multipliers in PHYSICS order; `friction` itself sets the friction level."""
        return (1.0, self.mass_scale, self.strength_scale, self.gravity_scale)

    def __post_init__(self):
        if not all(math.isfinite(x) and 0 < x < 10 for x in self.scales):
            raise ValueError("mass_scale, strength_scale, and gravity_scale must lie in (0, 10)")
        if not all(math.isfinite(x) and 0 <= x < 1 for x in self.randomization):
            raise ValueError("Physics randomization fractions must lie in [0, 1)")
        for name in ("terrain_relative_height", "world_frame_lidar", "linear_velocities", "continual"):
            if type(getattr(self, name)) is not bool:
                raise ValueError(f"{name} must be a boolean")
        if type(self.physics_ramp_steps) is not int or self.physics_ramp_steps < 1:
            raise ValueError("physics_ramp_steps must be a positive integer")
        if not math.isfinite(self.spawn_pitch):
            raise ValueError("spawn_pitch must be finite")
        if self.continual and self.progress_mode == "upright":
            # x * posture grows without bound, and the reward would depend on the hidden position.
            raise ValueError("continual environments need progress_mode = distance")
        if self.continual and (self.upright_reward or self.finish_reward):
            raise ValueError("continual rewards have no upright_reward or finish_reward; set them to 0")
        if not (self.fall_timeout > 0 and self.sink_depth > 0):
            raise ValueError("fall_timeout and sink_depth must be positive")
        if self.timestep <= 0 or self.frame_skip < 1 or self.episode_length < 1:
            raise ValueError("Time settings must be positive")
        if self.lidar_count < 1 or self.lidar_range <= 0 or self.reset_noise < 0:
            raise ValueError("Invalid sensor or reset settings")
        if self.progress_mode not in ("distance", "upright"):
            raise ValueError("progress_mode must be distance or upright")
        if self.progress_scale <= 0 or self.control_cost < 0:
            raise ValueError("Progress scale must be positive; control cost nonnegative")
        if type(self.angle_harmonics) is not int or self.angle_harmonics < 1:
            raise ValueError("angle_harmonics must be a positive integer")
        if not 0 < self.friction < 10:
            raise ValueError("friction must be positive and below 10")
        if self.finish_reward < 0:
            raise ValueError("finish_reward must be nonnegative")
        if self.control_mode not in ("torque", "position"):
            raise ValueError("control_mode must be torque or position")
        for name in ("upright_reward", "fall_penalty"):
            value = getattr(self, name)
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative")


class State(eqx.Module):
    data: mjx.Data
    terrain: Array
    steps: Array
    reward: Array
    terminated: Array
    truncated: Array
    action: Array
    level: Array
    success: Array
    fallen_steps: Array  # consecutive steps fallen
    physics: Array  # [friction, mass, strength, gravity] scales now in effect
    physics_noise: Array  # this episode's randomization factors, kept across regimes
    rng_data: Array  # raw PRNG key data (typed keys do not serialise) for new terrain
    dx: Array  # forward distance covered by the last action
    fallen: Array

    @property
    def done(self):
        return self.terminated | self.truncated


def _xml(config: EnvConfig, walker: WalkerConfig, boxes: np.ndarray, ground_count: int) -> str:
    xml = ET.fromstring(f'''<mujoco model="{walker.name}">
    <compiler angle="radian"/>
    <option timestep="{config.timestep}" gravity="0 0 -9.81" solver="CG" iterations="6" ls_iterations="4" integrator="Euler"/>
    <default><geom friction="{config.friction} 0.01 0.001" contype="2" conaffinity="1" condim="3" solref="0.02 1"/></default>
    <visual><global offwidth="960" offheight="540"/></visual>
    <worldbody><light pos="0 -3 6"/></worldbody>
    </mujoco>''')
    world = xml.find("worldbody")
    assert world is not None
    for i, (left, right, bottom, top) in enumerate(boxes):
        ground = i < ground_count
        ET.SubElement(world, "geom", name=f"ground{i}" if ground else f"head-hitter{i - ground_count}",
                      type="box", pos=f"{(left + right) / 2} 0 {(top + bottom) / 2}",
                      size=f"{(right - left) / 2} 0.6 {(top - bottom) / 2}", contype="1", conaffinity="2",
                      rgba="0.5 0.6 0.5 1" if ground else "0.74 0.38 0.21 1")
    walker.assemble(world, ET.SubElement(xml, "actuator"), ET.SubElement(xml, "sensor"))
    return ET.tostring(xml, encoding="unicode")


class WalkerEnv:
    def __init__(self, config: EnvConfig = EnvConfig(), terrain: TerrainConfig = TerrainConfig(),
                 curriculum: CurriculumConfig | None = None, walker: WalkerConfig | None = None):
        self.config = config
        self.walker = walker or default_walker()
        self.curriculum = curriculum or CurriculumConfig((Level("course", 1, terrain),))
        self.terrain_config = self.curriculum.levels[0].terrain
        if config.continual:
            for level in self.curriculum.levels:
                if isinstance(level.terrain, FixedTerrain) or level.terrain.central_gap_width:
                    raise ValueError("continual environments need sampled terrain without a central gap")
                if level.terrain.slots < 6 or level.terrain.spacing < 1:
                    raise ValueError("continual terrain needs slots >= 6 and spacing >= 1")
        self._floor_bottom = self.curriculum.floor_bottom
        self._head_hitters = self.curriculum.has_head_hitters
        self._ground_count = rectangle_count(self.terrain_config)
        if isinstance(self.terrain_config, FixedTerrain):
            overhead_count = len(self.terrain_config.overhead)
        else:
            overhead_count = self.terrain_config.slots if self._head_hitters else 0
        self._box_count = self._ground_count + overhead_count
        placeholder = np.tile([-0.1, 0.1, -1.0, 0.0], (self._box_count, 1))
        self.model = mujoco.MjModel.from_xml_string(_xml(config, self.walker, placeholder, self._ground_count))  # pyright: ignore[reportAttributeAccessIssue]
        self._foot_geoms = jnp.array([False] * self._box_count + [geom.contact for body in self.walker.ordered_bodies
                                                          for geom in body.geoms])
        self._geom_bodies = jnp.asarray(self.model.geom_bodyid)
        self.weight = float(self.model.body_mass.sum()) * 9.81
        self.action_size = self.model.nu
        rate_width = 1 if config.linear_velocities else 2 * config.angle_harmonics
        self.observation_size = ((2 * config.angle_harmonics + rate_width) * (self.model.nq - 2)
                                 + 2 + self.model.nsensordata + config.lidar_count)
        self._level_physics = jnp.array([level.physics_scales for level in self.curriculum.levels])
        joint_ids = self.model.actuator_trnid[:, 0]
        self._motor_qpos = jnp.asarray(self.model.jnt_qposadr[joint_ids])
        self._motor_qvel = jnp.asarray(self.model.jnt_dofadr[joint_ids])
        motors = [joint.motor for joint in self.walker.motors]
        self._target_low = jnp.array([m.target_range[0] for m in motors if m])
        self._target_high = jnp.array([m.target_range[1] for m in motors if m])
        self._neutral = jnp.array([sum(m.target_range) / 2 if m.neutral is None else m.neutral for m in motors if m])
        self._kp = jnp.array([m.kp for m in motors if m])
        self._kd = jnp.array([m.kd for m in motors if m])
        self._torque_limit = jnp.array([m.torque_limit for m in motors if m])
        self.mjx_model = mjx.put_model(self.model)
        self._data = mjx.make_data(self.mjx_model)
        self._fall_steps = max(1, math.ceil(config.fall_timeout / (config.timestep * config.frame_skip) - 1e-9))

    def with_sharding(self, sharding: jax.sharding.NamedSharding) -> "WalkerEnv":
        """Copy the environment with its JAX constants on the training mesh."""
        env = copy(self)
        vars(env).update(jax.tree.map(
            lambda value: jax.device_put(value, sharding) if isinstance(value, jax.Array) else value,
            vars(self)))
        return env

    def _model(self, terrain: Array, physics: Array):
        model = self.mjx_model
        friction, mass, strength, gravity = physics
        model = model.replace(geom_friction=model.geom_friction.at[:, 0].multiply(friction),
                              body_mass=model.body_mass * mass, body_inertia=model.body_inertia * mass,
                              actuator_gear=model.actuator_gear.at[:, 0].multiply(strength),
                              opt=model.opt.replace(gravity=model.opt.gravity * gravity))
        boxes = self._boxes(terrain)
        left, right, bottom, top = boxes.T
        pos = jnp.stack(((left + right) / 2, jnp.zeros(len(boxes)), (top + bottom) / 2), -1)
        size = jnp.stack(((right - left) / 2, jnp.full(len(boxes), 0.6), (top - bottom) / 2), -1)
        return model.replace(geom_pos=model.geom_pos.at[:len(boxes)].set(pos),
                             geom_size=model.geom_size.at[:len(boxes)].set(size),
                             geom_rbound=model.geom_rbound.at[:len(boxes)].set(jnp.linalg.norm(size, axis=-1)))

    @property
    def _window(self) -> TerrainConfig:
        """The sliding window's shape; continual environments only have sampled terrain."""
        assert isinstance(self.terrain_config, TerrainConfig)
        return self.terrain_config

    def _boxes(self, terrain: Array) -> Array:
        return course_boxes(terrain, self.terrain_config, self._floor_bottom, sliding=self.config.continual)

    def reset(self, key: Array, level=0, replay: bool = True) -> State:
        """Start an episode at `level`. Training resets may instead replay an earlier level
        (`curriculum.replay`); the state records the level actually played, so replayed
        episodes never count toward promotion. Evaluation passes replay=False."""
        if replay and self.curriculum.replay:
            replay_key, earlier_key = jax.random.split(jax.random.fold_in(key, 1))
            earlier = jax.random.randint(earlier_key, (), 0, jnp.maximum(level, 1))
            level = jnp.where(jax.random.uniform(replay_key) < self.curriculum.replay, earlier, level)
        terrain_key, pose_key, physics_key = jax.random.split(key, 3)
        spread = jnp.array(self.config.randomization)
        noise = 1 + spread * jax.random.uniform(physics_key, (4,), minval=-1.0, maxval=1.0)
        physics = jnp.array(self.config.scales) * self._level_physics[level] * noise
        terrain = jnp.stack([
            sample_sliding_terrain(terrain_key, cast(TerrainConfig, x.terrain), head_hitters=self._head_hitters)
            if self.config.continual else sample_terrain(terrain_key, x.terrain, head_hitters=self._head_hitters)
            for x in self.curriculum.levels])[level]
        pose = jax.random.uniform(pose_key, (self.model.nq,), minval=-self.config.reset_noise, maxval=self.config.reset_noise)
        pose = pose.at[2].add(self.config.spawn_pitch)
        data = self._data.replace(qpos=pose, qvel=jnp.zeros(self.model.nv), ctrl=jnp.zeros(self.action_size))
        data = mjx.forward(self._model(terrain, physics), data)
        return State(data, terrain, jnp.array(0), jnp.float32(0), jnp.array(False), jnp.array(False),
                     jnp.zeros(self.action_size), jnp.asarray(level), jnp.array(False), jnp.array(0), physics,
                     noise, jax.random.key_data(jax.random.fold_in(key, 2)), jnp.float32(0),
                     self.is_fallen(data, terrain))

    def motor_control(self, data: mjx.Data, action: Array) -> Array:
        """Map normalized commands to normalized motor torque at each physics step."""
        action = jnp.clip(jnp.nan_to_num(action), -1.0, 1.0)
        if self.config.control_mode == "torque":
            return action
        target = self._neutral + action * jnp.where(action >= 0, self._target_high - self._neutral,
                                                    self._neutral - self._target_low)
        torque = self._kp * (target - data.qpos[self._motor_qpos]) - self._kd * data.qvel[self._motor_qvel]
        return jnp.clip(torque / self._torque_limit, -1.0, 1.0)

    def height(self, data: mjx.Data, terrain: Array | None = None, relative: bool | None = None) -> Array:
        """Torso height above the local base floor (steps included), or above whatever
        surface lies beneath when `relative` (default: terrain_relative_height; pits included)."""
        relative = self.config.terrain_relative_height if relative is None else relative
        x = data.qpos[0]
        if terrain is None:
            floor = 0.0
        elif not relative:
            floor = (sliding_floor_elevation(x, terrain, self._window) if self.config.continual
                     else floor_elevation(x, terrain, self.terrain_config))
        else:
            if self.config.continual:
                # Row 0 is the backstop wall: touching it must not raise the floor under the torso.
                rect = sliding_rectangles(terrain, self._window)[1:]
                outside = sliding_floor_elevation(x, terrain, self._window)
            else:
                rect, outside = rectangles(terrain, self.terrain_config), 0.0
            inside = (x >= rect[:, 0]) & (x <= rect[:, 1])
            floor = jnp.max(jnp.where(inside, rect[:, 2], -jnp.inf))
            floor = jnp.where(jnp.isfinite(floor), floor, outside)
        return self.walker.spawn_height + data.qpos[1] - floor

    def is_fallen(self, data: mjx.Data, terrain: Array) -> Array:
        """Torso below half standing height, or pitched past 1.4 rad."""
        low = self.height(data, terrain) < 0.5 * self.walker.spawn_height
        return low | (jnp.cos(data.qpos[2]) < jnp.cos(1.4))

    def posture_score(self, data: mjx.Data, terrain: Array | None = None, relative: bool | None = None) -> Array:
        height = jnp.clip((self.height(data, terrain, relative) - 0.4 * self.walker.spawn_height)
                          / (0.4 * self.walker.spawn_height), 0.0, 1.0)
        upright = jnp.clip(jnp.cos(data.qpos[2]), 0.0, 1.0)
        return height * upright

    def potential(self, data: mjx.Data, terrain: Array | None = None) -> Array:
        """Progress field, optionally weighted by recoverable upright posture. Posture uses
        the base floor even with terrain_relative_height: surface heights jump at pit and
        block edges, which would turn into reward cliffs and spikes."""
        value = self.config.progress_scale * jnp.minimum(data.qpos[0], self.terrain_config.length)
        if self.config.progress_mode == "upright":
            value *= self.posture_score(data, terrain, relative=False)
        return value

    def episode_weight(self, physics: Array) -> Array:
        """Body weight (N) under this episode's mass and gravity scales."""
        return self.weight * physics[1] * physics[3]

    def step(self, state: State, action: Array) -> State:
        return self.transition(state, action)[0]

    def step_with_efficiency(self, state: State, action: Array, efficiency_weight: Array) -> State:
        return self.transition(state, action, efficiency_weight)[0]

    def _painful_contact(self, data: mjx.Data, blocks: Array) -> Array:
        """Check penetrating block contacts, allowing support from below a foot sole."""
        contact = data._impl.contact  # pyright: ignore[reportPrivateUsage, reportAttributeAccessIssue]
        first, second = jnp.maximum(contact.geom.T, 0)
        block_first = blocks[first]
        walker_geom = jnp.where(block_first, second, first)
        body = self._geom_bodies[walker_geom]
        up = data.xmat[body, :, 2]
        normal = jnp.where(block_first[:, None], contact.frame[:, 0, :], -contact.frame[:, 0, :])
        contact_offset = contact.pos - data.geom_xpos[walker_geom]
        sole = (self._foot_geoms[walker_geom] & (jnp.sum(contact_offset * up, axis=-1) < 0)
                & (jnp.sum(normal * up, axis=-1) > math.sqrt(0.5)) & (normal[:, 2] > 0))
        return jnp.any((block_first | blocks[second]) & (body != 0) & (contact.dist <= 0) & ~sole)

    def transition(self, state: State, action: Array, efficiency_weight: Array | float = 0.0) -> tuple[State, Array]:
        """Step physics and integrate absolute actuator work (J), including braking work.

        Continual environments never end: the terrain window scrolls under the walker, regimes
        cycle on a schedule, and reward is forward distance minus costs."""
        action = jnp.clip(jnp.nan_to_num(action), -1.0, 1.0)
        model = self._model(state.terrain, state.physics)
        pain_penalty = self.curriculum.pain_penalty
        if pain_penalty:
            blocks = jnp.zeros(self.model.ngeom, dtype=bool)
            if isinstance(self.terrain_config, FixedTerrain):
                blocks = blocks.at[:self._box_count].set(state.terrain[:, 4] > 0)
            else:
                blocks = blocks.at[2:self._ground_count - 1:3].set(state.terrain[:, 1] > 0)
                if self._head_hitters:
                    blocks = blocks.at[self._ground_count:self._box_count].set(state.terrain[:, 5] > 0)

        def physics_step(_, carry):
            data, work, hit = carry
            ctrl = self.motor_control(data, action)
            following = mjx.step(model, data.replace(ctrl=ctrl))
            velocity = (data.qvel[self._motor_qvel] + following.qvel[self._motor_qvel]) / 2
            power = jnp.abs(following.qfrc_actuator[self._motor_qvel] * velocity)
            work += einx.sum("motor ->", power) * self.config.timestep  # pyright: ignore[reportPrivateImportUsage]
            if pain_penalty:
                hit |= self._painful_contact(following, blocks)
            return following, work, hit

        data, work, hit = jax.lax.fori_loop(0, self.config.frame_skip, physics_step,
                                           (state.data, jnp.float32(0), jnp.array(False)))
        work = jnp.where(jnp.isfinite(work), work, 0.0)
        finite = jnp.all(jnp.isfinite(data.qpos)) & jnp.all(jnp.isfinite(data.qvel))
        dx = jnp.where(finite, data.qpos[0] - state.data.qpos[0], 0.0)
        if self.config.continual:
            reward = self.config.progress_scale * dx
        else:
            # The progress field saturates at the goal: running off the course earns no extra reward.
            reward = self.potential(data, state.terrain) - self.potential(state.data, state.terrain)
        reward -= self.config.control_cost * jnp.mean(data.ctrl ** 2)
        duration = self.config.timestep * self.config.frame_skip
        if self.config.upright_reward:
            reward += self.config.upright_reward * duration * self.posture_score(data, state.terrain)
        reward -= efficiency_weight * work / self.episode_weight(state.physics)
        reward -= pain_penalty * hit
        reward = jnp.where(finite, reward, -1.0)
        # Preserve a finite observation so a failed simulation cannot poison replay.
        previous = state.data
        if self.config.continual:
            # No reset will follow, so stop the walker or it would diverge again from the same state.
            previous = previous.replace(qvel=jnp.zeros_like(previous.qvel),
                                        qacc_warmstart=jnp.zeros_like(previous.qacc_warmstart))
        data = jax.lax.cond(finite, lambda: data, lambda: previous)
        fallen = self.is_fallen(data, state.terrain)
        reward -= jnp.where(fallen & finite, self.config.fall_penalty * duration, 0.0)
        fallen_steps = jnp.where(fallen, state.fallen_steps + 1, 0)
        steps = state.steps + 1
        terrain, rng_data, level, physics = state.terrain, state.rng_data, state.level, state.physics
        if self.config.continual:
            terminated = truncated = success = jnp.array(False)
            if self.curriculum.regime_steps:
                level, physics = self._regime(steps, state)
            data, terrain, rng_data = self._scroll(data, terrain, rng_data, level, physics)
        else:
            # Hopeless states end the episode: fallen for too long, or sunk into a pit.
            stuck = fallen_steps >= self._fall_steps
            sunk = self.height(data, state.terrain) < -self.config.sink_depth
            # The finish line always ends the episode; crossing it fallen is a failure.
            finished = data.qpos[0] >= self.terrain_config.length
            success = finished & ~fallen & finite
            reward += jnp.where(success, self.config.finish_reward, 0.0)
            terminated = finished | stuck | sunk | ~finite | (data.qpos[0] < -1.5)
            truncated = (steps >= self.config.episode_length) & ~terminated
        return State(data, terrain, steps, reward, terminated, truncated, action, level, success, fallen_steps,
                     physics, state.physics_noise, rng_data, dx, fallen), work

    def _regime(self, steps: Array, state: State) -> tuple[Array, Array]:
        """The level scheduled after `steps` actions, and physics ramped linearly toward it."""
        period = self.curriculum.regime_steps
        assert period is not None
        level = (steps // period) % len(self.curriculum.levels)
        target = jnp.array(self.config.scales) * self._level_physics[level] * state.physics_noise
        remaining = jnp.maximum(self.config.physics_ramp_steps - steps % period, 1)
        return level, state.physics + (target - state.physics) / remaining

    def _scroll(self, data: mjx.Data, terrain: Array, rng_data: Array, level: Array,
                physics: Array) -> tuple[mjx.Data, Array, Array]:
        """Once the walker is a slot ahead, drop the slot behind, sample a new one in front,
        and shift the walker back with it. Nothing the policy observes changes."""
        spacing = self._window.spacing

        def shift():
            key, slot_key = jax.random.split(jax.random.wrap_key_data(rng_data))
            slot = jnp.stack([sample_slot(slot_key, cast(TerrainConfig, x.terrain), terrain[-1, 0],
                                          head_hitters=self._head_hitters) for x in self.curriculum.levels])[level]
            scrolled = jnp.concatenate((terrain[1:], slot[None]))
            moved = mjx.forward(self._model(scrolled, physics), data.replace(qpos=data.qpos.at[0].add(-spacing)))
            # Touch sensors keep the values this action produced.
            return moved.replace(sensordata=data.sensordata), scrolled, jax.random.key_data(key)

        return jax.lax.cond(data.qpos[0] >= spacing, shift, lambda: (data, terrain, rng_data))

    def lidar(self, state: State) -> Array:
        """Exact planar ray intersections with the same boxes used by physics."""
        boxes = self._boxes(state.terrain)
        low = boxes[:, (0, 2)]
        high = boxes[:, (1, 3)]
        if self.config.world_frame_lidar:
            angle = jnp.linspace(-jnp.pi / 2, jnp.pi / 6, self.config.lidar_count)
        else:
            angle = jnp.linspace(-jnp.pi / 2, jnp.pi / 12, self.config.lidar_count) - state.data.qpos[2]
        direction = jnp.stack((jnp.cos(angle), jnp.sin(angle)), -1)
        origin = jnp.stack((state.data.qpos[0], self.walker.spawn_height + state.data.qpos[1]))
        direction = jnp.where(jnp.abs(direction) < 1e-6, 1e-6, direction)
        t1 = (low[None, :, :] - origin) / direction[:, None, :]
        t2 = (high[None, :, :] - origin) / direction[:, None, :]
        near = jnp.maximum(jnp.min(jnp.stack((t1, t2)), axis=0).max(-1), 0)
        far = jnp.max(jnp.stack((t1, t2)), axis=0).min(-1)
        visible = far >= near
        if self._head_hitters:
            active = state.terrain[:, 5] > 0
            visible = visible.at[:, self._ground_count:].set(visible[:, self._ground_count:] & active)
        distances = jnp.where(visible, near, self.config.lidar_range)
        return jnp.clip(distances.min(-1), 0, self.config.lidar_range) / self.config.lidar_range

    def fourier(self, angle: Array) -> Array:
        """sin/cos at harmonics 1..K of each angle: smooth, wrap-free, [..., 2K]."""
        phase = angle[..., None] * jnp.arange(1, self.config.angle_harmonics + 1)
        return jnp.concatenate((jnp.sin(phase), jnp.cos(phase)), -1)

    def observation(self, state: State) -> Array:
        """Absolute pitch and joint angles (parent-relative) as Fourier features; angular
        rates as Fourier features of the angle change per action, or as rad/s / 10 with
        linear_velocities; world-frame root velocity, foot contacts, lidar. No height,
        course position, or previous action."""
        qpos, qvel = state.data.qpos, state.data.qvel
        dt = self.config.timestep * self.config.frame_skip
        angles = self.fourier(qpos[2:]).ravel()
        speeds = jnp.clip(qvel[2:], -20, 20)
        rates = speeds / 10.0 if self.config.linear_velocities else self.fourier(speeds * dt).ravel()
        observation = jnp.concatenate((angles, rates, jnp.clip(qvel[:2], -20, 20) / 5.0,
                                       jnp.tanh(state.data.sensordata / 100.0), self.lidar(state)))
        return observation.astype(jnp.float32)

    def symmetry(self) -> tuple[np.ndarray, np.ndarray] | None:
        """Return `(obs_perm, act_perm)` for y -> -y reflection, or `None` if asymmetric."""
        perms = self.walker.mirror_permutations()
        if perms is None:
            return None
        joint_perm, motor_perm, contact_perm = perms
        k = 2 * self.config.angle_harmonics
        angle_perm = np.arange((1 + len(joint_perm)) * k, dtype=np.int32)
        for j, mirror_j in enumerate(joint_perm):
            angle_perm[(1 + j) * k:(2 + j) * k] = np.arange((1 + mirror_j) * k, (2 + mirror_j) * k, dtype=np.int32)
        if self.config.linear_velocities:  # one rate each for pitch and every joint
            joints = np.concatenate(([0], 1 + np.asarray(joint_perm, dtype=np.int32)))
            rate_perm = len(angle_perm) + joints.astype(np.int32)
        else:
            rate_perm = len(angle_perm) + angle_perm
        vel_offset = len(angle_perm) + len(rate_perm)
        vel_perm = np.arange(vel_offset, vel_offset + 2, dtype=np.int32)
        contact_offset = vel_offset + 2
        contacts = contact_offset + np.asarray(contact_perm, dtype=np.int32)
        lidar_offset = contact_offset + len(contact_perm)
        lidar_perm = np.arange(lidar_offset, lidar_offset + self.config.lidar_count, dtype=np.int32)
        obs_perm = np.concatenate((angle_perm, rate_perm, vel_perm, contacts, lidar_perm))
        act_perm = np.asarray(motor_perm, dtype=np.int32)
        assert obs_perm.shape == (self.observation_size,)
        assert act_perm.shape == (self.action_size,)
        assert np.array_equal(obs_perm[obs_perm], np.arange(len(obs_perm)))
        assert np.array_equal(act_perm[act_perm], np.arange(len(act_perm)))
        return obs_perm, act_perm

    def cpu_model(self, state: State) -> mujoco.MjModel:  # pyright: ignore[reportAttributeAccessIssue]
        """Build the corresponding CPU model, terrain and randomized physics included, for
        saved-episode inspection."""
        boxes = np.asarray(self._boxes(state.terrain))
        if self._head_hitters:
            active = np.asarray(state.terrain[:, 5]) > 0
            boxes = np.concatenate((boxes[:self._ground_count], boxes[self._ground_count:][active]))
        model = mujoco.MjModel.from_xml_string(_xml(self.config, self.walker, boxes, self._ground_count))  # pyright: ignore[reportAttributeAccessIssue]
        friction, mass, strength, gravity = np.asarray(state.physics, float)
        model.geom_friction[:, 0] *= friction
        model.body_mass[:] *= mass
        model.body_inertia[:] *= mass
        model.actuator_gear[:, 0] *= strength
        model.opt.gravity[:] *= gravity
        return model
