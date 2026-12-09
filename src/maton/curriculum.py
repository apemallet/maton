"""Course definitions and success-rate-gated level progression."""

from dataclasses import asdict, dataclass, field
from pathlib import Path
import math
import tomllib
from typing import Any

from maton.terrain import FixedTerrain, Terrain, TerrainConfig


@dataclass(frozen=True)
class Level:
    """Promote after `successes_required` successes among the last `window` episodes here."""
    name: str
    successes_required: int
    terrain: Terrain
    window: int = 10
    efficiency_penalty: float = 0.0  # reward per J/(body mass * gravity), active throughout this level
    # Physics multipliers while this level is active, on top of the environment's own.
    friction_scale: float = 1.0
    mass_scale: float = 1.0
    strength_scale: float = 1.0
    gravity_scale: float = 1.0

    @property
    def physics_scales(self) -> tuple[float, float, float, float]:
        """Multipliers in PHYSICS order: friction, mass, strength, gravity."""
        return (self.friction_scale, self.mass_scale, self.strength_scale, self.gravity_scale)

    def __post_init__(self):
        if not all(math.isfinite(x) and 0 < x < 10 for x in self.physics_scales):
            raise ValueError("Level physics scales must lie in (0, 10)")
        if not math.isfinite(self.efficiency_penalty) or self.efficiency_penalty < 0:
            raise ValueError("efficiency_penalty must be finite and nonnegative")
        if not self.name:
            raise ValueError("Curriculum levels need names")
        if type(self.successes_required) is not int or self.successes_required < 1:
            raise ValueError("successes_required must be a positive integer")
        if type(self.window) is not int or self.window < self.successes_required:
            raise ValueError("window must be an integer of at least successes_required")


@dataclass(frozen=True)
class CurriculumConfig:
    levels: tuple[Level, ...]
    replay: float = 0.0  # chance a training episode replays a uniformly chosen earlier level
    pain_penalty: float = 0.0  # reward deducted once per action with a non-sole block contact
    regime_steps: int | None = None  # continual only: actions per environment before the next level

    def __post_init__(self):
        if self.regime_steps is not None and (type(self.regime_steps) is not int or self.regime_steps < 1):
            raise ValueError("regime_steps must be a positive integer")
        if not self.levels:
            raise ValueError("Curriculum needs at least one level")
        if not (math.isfinite(self.replay) and 0 <= self.replay < 1):
            raise ValueError("replay must be a probability below 1")
        if not math.isfinite(self.pain_penalty) or self.pain_penalty < 0:
            raise ValueError("pain_penalty must be finite and nonnegative")
        topology = {("fixed", terrain.length, len(terrain.floor), len(terrain.overhead))
                    if isinstance(terrain, FixedTerrain)
                    else ("sampled", terrain.slots, terrain.spacing, terrain.start_length, terrain.run_out)
                    for terrain in (level.terrain for level in self.levels)}
        if len(topology) != 1:
            raise ValueError("Levels must share terrain topology (fixed MJX shapes)")
        if len({x.name for x in self.levels}) != len(self.levels):
            raise ValueError("Curriculum level names must be unique")
        if self.replay > 0 and len({x.efficiency_penalty for x in self.levels}) > 1:
            raise ValueError("replay needs one efficiency_penalty across levels: replayed episodes "
                             "would mix unpenalized and penalized rewards in one replay buffer")

    @classmethod
    def load(cls, path: Path) -> "CurriculumConfig":
        with path.open("rb") as handle:
            return cls.from_dict(tomllib.load(handle))

    @classmethod
    def from_dict(cls, values: dict[str, Any]) -> "CurriculumConfig":
        if values.keys() - {"levels", "terrain", "successes_required", "window", "replay",
                            "efficiency_penalty", "pain_penalty", "regime_steps"}:
            raise ValueError("Unknown curriculum settings")
        shared = values.get("terrain", {})
        required, window = values.get("successes_required", 4), values.get("window", 10)
        efficiency = values.get("efficiency_penalty", 0.0)
        if not math.isfinite(efficiency) or efficiency < 0:
            raise ValueError("efficiency_penalty must be finite and nonnegative")
        scales = ("friction_scale", "mass_scale", "strength_scale", "gravity_scale")
        levels = []
        for entry in values.get("levels", []):
            if entry.keys() - {"name", "successes_required", "window", "terrain", "efficiency_penalty", *scales}:
                raise ValueError("Unknown curriculum level settings")
            terrain = shared | entry.get("terrain", {})
            geometry = FixedTerrain(**terrain) if "length" in terrain else TerrainConfig(**terrain)
            levels.append(Level(entry["name"], entry.get("successes_required", required), geometry,
                                entry.get("window", window), entry.get("efficiency_penalty", efficiency),
                                **{name: entry[name] for name in scales if name in entry}))
        return cls(tuple(levels), values.get("replay", 0.0), values.get("pain_penalty", 0.0),
                   values.get("regime_steps"))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @property
    def floor_bottom(self) -> float:
        depths = [-min(row[3] for row in terrain.floor) if isinstance(terrain, FixedTerrain)
                  else max(terrain.gap_height, terrain.central_gap_depth) - terrain.elevation[0]
                  for terrain in (level.terrain for level in self.levels)]
        return -max(1.0, max(depths) + 0.5)

    @property
    def has_head_hitters(self) -> bool:
        return any(isinstance(level.terrain, TerrainConfig) and level.terrain.head_hitter_frequency > 0
                   for level in self.levels)


@dataclass
class CurriculumProgress:
    config: CurriculumConfig
    level: int = 0
    recent: list[bool] = field(default_factory=list)  # outcomes at this level, oldest first
    complete: bool = False

    def __post_init__(self):
        if not 0 <= self.level < len(self.config.levels):
            raise ValueError(f"Curriculum level {self.level + 1} is outside 1..{len(self.config.levels)}")

    @property
    def efficiency_weight(self) -> float:
        """The active level defines its reward, independently of curriculum completion."""
        return self.config.levels[self.level].efficiency_penalty

    @property
    def successes(self) -> int:
        return sum(self.recent)

    def record(self, success: bool, episode_level: int) -> bool:
        """Count an episode toward promotion; only episodes from the current level count."""
        if self.complete or episode_level != self.level:
            return False
        level = self.config.levels[self.level]
        self.recent = (self.recent + [bool(success)])[-level.window:]
        if self.successes < level.successes_required:
            return False
        if self.level == len(self.config.levels) - 1:
            self.complete = True
            return False
        self.level += 1
        self.recent = []
        return True

    def state(self) -> dict[str, Any]:
        """Exact progress for resumable training."""
        return dict(level=self.level, recent=list(self.recent), complete=self.complete)

    def restore(self, state: dict[str, Any]) -> None:
        self.level, self.recent, self.complete = state["level"], list(state["recent"]), state["complete"]

    def snapshot(self) -> dict[str, Any]:
        level = self.config.levels[self.level]
        return dict(level=self.level, name=level.name, successes=self.successes,
                    successes_required=level.successes_required, window=level.window,
                    complete=self.complete, efficiency_weight=self.efficiency_weight)
