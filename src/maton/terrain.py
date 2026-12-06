"""Fixed-topology, randomly sampled courses with floor and suspended obstacles."""
from dataclasses import dataclass
import math
from typing import cast

import einx
import jax
import jax.numpy as jnp
from jaxtyping import Array

Range = tuple[float, float]


def _range(value) -> Range:
    """A scalar is an exact value; a [min, max] pair is sampled uniformly."""
    low, high = (value, value) if isinstance(value, (int, float)) else tuple(value)
    if not (math.isfinite(low) and math.isfinite(high) and 0 <= low <= high):
        raise ValueError("Ranges need finite 0 <= min <= max")
    return float(low), float(high)


@dataclass(frozen=True)
class TerrainConfig:
    slots: int = 6
    spacing: float = 1.5
    start_length: float = 2.0
    block_frequency: float = 0.2
    block_height: float = 0.12  # maximum; sampled from 50-100%
    block_width: Range = (0.2, 0.35)
    gap_frequency: float = 0.1
    gap_height: float = 0.15  # maximum depth; sampled from 50-100%
    gap_width: Range = (0.3, 0.6)  # up to `spacing`: neighbouring full-slot gaps merge into one trench
    step_frequency: float = 0.0  # chance per slot that the floor steps up or down
    step_height: Range = (0.05, 0.1)
    elevation: Range = (0.0, 0.3)  # floor stays within [min, max]; negative min allows lasting drops
    central_gap_width: float = 0.0  # exact, guaranteed pit in the middle slot; zero disables
    central_gap_depth: float = 0.0
    run_out: float = 1.0  # clear floor between the last obstacle slot and the finish line
    jitter: bool = True  # place each obstacle randomly within its slot, not centred
    jitter_margin: float = 0.15  # jittered obstacles keep this much floor at each slot edge
    head_hitter_frequency: float = 0.0  # chance per slot of a suspended block
    head_hitter_clearance: Range = (1.04, 1.12)  # underside height above the base floor
    head_hitter_thickness: float = 0.22

    def __post_init__(self):
        for name in ("block_width", "gap_width", "step_height", "head_hitter_clearance"):
            object.__setattr__(self, name, _range(getattr(self, name)))
        low, high = self.elevation
        if not (math.isfinite(low) and math.isfinite(high) and low <= 0 <= high):
            raise ValueError("elevation range must contain the start floor height 0")
        object.__setattr__(self, "elevation", (float(low), float(high)))
        if not (math.isfinite(self.central_gap_width) and math.isfinite(self.central_gap_depth)
                and 0 <= self.central_gap_width < self.spacing and self.central_gap_depth >= 0):
            raise ValueError("Central gap needs a finite width inside slot spacing and nonnegative depth")
        if bool(self.central_gap_width) != bool(self.central_gap_depth):
            raise ValueError("Central gap width and depth must both be positive or both zero")
        if self.central_gap_width and (self.slots % 2 != 1 or self.start_length != self.run_out):
            raise ValueError("Central gap needs odd slots and equal start_length/run_out")
        if self.slots < 1 or self.spacing <= 0 or self.start_length < 1:
            raise ValueError("Course needs slots, positive spacing, and at least 1m clear start")
        if not (math.isfinite(self.jitter_margin) and 0 <= self.jitter_margin < self.spacing / 2):
            raise ValueError("jitter_margin must be nonnegative and below half the spacing")
        if not (math.isfinite(self.run_out) and self.run_out >= 0):
            raise ValueError("run_out must be finite and nonnegative")
        frequencies = (self.block_frequency, self.gap_frequency, self.head_hitter_frequency)
        if not (all(0 <= x <= 1 for x in frequencies) and sum(frequencies) <= 1 and 0 <= self.step_frequency <= 1):
            raise ValueError("Obstacle frequencies must be probabilities with sum <= 1; step frequency must be in [0, 1]")
        if not (self.head_hitter_clearance[0] > 0 and math.isfinite(self.head_hitter_thickness)
                and self.head_hitter_thickness > 0):
            raise ValueError("Head hitters need positive clearance and finite positive thickness")
        if not (0 < self.block_width[0] and self.block_width[1] <= self.spacing
                and 0 < self.gap_width[0] and self.gap_width[1] <= self.spacing):
            raise ValueError("Obstacle widths must be positive and at most the slot spacing")
        if not all(math.isfinite(x) and x >= 0 for x in (self.block_height, self.gap_height)):
            raise ValueError("Heights and gap depths must be finite and nonnegative")
        if self.step_frequency and not 0 < self.step_height[0] <= self.step_height[1] <= high - low:
            raise ValueError("Steps need 0 < step_height <= the elevation range")

    @property
    def length(self) -> float:
        """Distance to the finish line."""
        return self.start_length + self.slots * self.spacing + self.run_out


def _elevation(key: Array, config: TerrainConfig) -> Array:
    """Random walk of floor heights: each slot may step up or down, staying in the elevation range."""
    change_key, sign_key, size_key = jax.random.split(key, 3)
    change = jax.random.uniform(change_key, (config.slots,)) < config.step_frequency
    up = jax.random.uniform(sign_key, (config.slots,)) < 0.5
    size = jax.random.uniform(size_key, (config.slots,), minval=config.step_height[0], maxval=config.step_height[1])

    def walk(level, x):
        change, up, size = x
        # Step the other way rather than leave the allowed band.
        low, high = config.elevation
        up = jnp.where(level + size > high, False, jnp.where(level - size < low, True, up))
        level = jnp.where(change, jnp.clip(level + jnp.where(up, size, -size), low, high), level)
        return level, level

    return jax.lax.scan(walk, jnp.float32(0), (change, up, size))[1]


def sample_terrain(key: Array, config: TerrainConfig, *, head_hitters: bool = False) -> Array:
    """Sample each slot's floor elevation, signed obstacle height, width, and centre offset.

    Curricula with suspended blocks also store the clearance and thickness, with zero
    thickness for empty slots. Keep those columns even on levels without head hitters.
    """
    kind_key, height_key, block_key, gap_key, step_key, place_key = jax.random.split(key, 6)
    kind = jax.random.uniform(kind_key, (config.slots,))
    scale = jax.random.uniform(height_key, (config.slots,), minval=0.5, maxval=1.0)
    block = kind < config.block_frequency
    gap_end = config.block_frequency + config.gap_frequency
    gap = (kind >= config.block_frequency) & (kind < gap_end)
    suspended = (kind >= gap_end) & (kind < gap_end + config.head_hitter_frequency)
    if config.central_gap_width:
        suspended = suspended.at[config.slots // 2].set(False)
    height = jnp.where(block, config.block_height, jnp.where(gap, -config.gap_height, 0.0)) * scale
    block_width = jax.random.uniform(block_key, (config.slots,), minval=config.block_width[0], maxval=config.block_width[1])
    gap_width = jax.random.uniform(gap_key, (config.slots,), minval=config.gap_width[0], maxval=config.gap_width[1])
    width = jnp.where(block | suspended, block_width, gap_width)
    elevation = _elevation(step_key, config) if config.step_frequency else jnp.zeros(config.slots)
    free = jnp.maximum((config.spacing - width) / 2 - config.jitter_margin, 0.0) * config.jitter
    offset = jax.random.uniform(place_key, (config.slots,), minval=-1.0, maxval=1.0) * free
    terrain = jnp.stack((elevation, height, width, offset), axis=-1)
    if config.central_gap_width:
        middle = config.slots // 2
        terrain = terrain.at[middle, 1:].set(jnp.array([-config.central_gap_depth, config.central_gap_width, 0.0]))
    if head_hitters or config.head_hitter_frequency:
        clearance = jax.random.uniform(jax.random.fold_in(key, 1), (config.slots,),
                                       minval=config.head_hitter_clearance[0], maxval=config.head_hitter_clearance[1])
        thickness = jnp.where(suspended, config.head_hitter_thickness, 0.0)
        terrain = jnp.column_stack((terrain, clearance, thickness))
    return terrain


BEYOND_FINISH = 2.0  # floor past the finish line, so no course ends in a drop


def rectangle_count(config: TerrainConfig) -> int:
    return 2 + 3 * config.slots


def rectangles(terrain: Array, config: TerrainConfig) -> Array:
    """Return [rectangle, (left, right, top)] for the floor: the start strip,
    three tiles per slot (floor, obstacle, floor), then run-out floor at the last slot's elevation."""
    middle = config.start_length + (jnp.arange(config.slots) + 0.5) * config.spacing
    start = middle - config.spacing / 2
    end = middle + config.spacing / 2
    elevation, center = terrain[:, 0], middle + terrain[:, 3]
    left = jnp.clip(center - terrain[:, 2] / 2, start, end)
    right = jnp.clip(center + terrain[:, 2] / 2, start, end)
    tiles = jnp.stack((jnp.stack((start, left, elevation), -1),
                       jnp.stack((left, right, elevation + terrain[:, 1]), -1),
                       jnp.stack((right, end, elevation), -1)), axis=1)
    flat = cast(Array, einx.id("slot part coord -> (slot part) coord", tiles))  # pyright: ignore[reportPrivateImportUsage]
    slots_end = config.start_length + config.slots * config.spacing
    finish = jnp.stack((jnp.float32(slots_end), jnp.float32(config.length + BEYOND_FINISH), elevation[-1]))
    return jnp.concatenate((jnp.array([[-2.0, config.start_length, 0.0]]), flat, finish[None]))


def floor_elevation(x: Array, terrain: Array, config: TerrainConfig) -> Array:
    """Base floor height under x, ignoring blocks and gaps: 0 at the start, the last
    slot's elevation through the run-out."""
    slot = jnp.clip(jnp.floor((x - config.start_length) / config.spacing), -1, config.slots - 1).astype(jnp.int32)
    return jnp.where(slot < 0, 0.0, terrain[jnp.maximum(slot, 0), 0])


def course_boxes(terrain: Array, config: TerrainConfig, floor_bottom: float) -> Array:
    """Return (left, right, bottom, top) bounds for physics, inspection, and lidar."""
    floor = rectangles(terrain, config)
    ground = jnp.column_stack((floor[:, :2], jnp.full(len(floor), floor_bottom), floor[:, 2]))
    if terrain.shape[1] == 4:
        return ground
    active = terrain[:, 5] > 0
    # Keep unused colliders below the course, with valid positive box dimensions.
    bottom = jnp.where(active, terrain[:, 0] + terrain[:, 4], floor_bottom - 2.0)
    top = bottom + jnp.where(active, terrain[:, 5], 0.1)
    suspended = jnp.column_stack((floor[2:-1:3, :2], bottom, top))
    return jnp.concatenate((ground, suspended))
